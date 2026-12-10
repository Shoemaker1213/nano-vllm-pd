from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.enable_chunked_prefill = config.enable_chunked_prefill
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size,config.enable_prefix_caching)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        is_preempt = False
        scheduled_seqs = []
        num_batched_tokens = 0
        if not self.enable_chunked_prefill:
        # prefill
            while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
                seq = self.waiting[0]
                remaining = self.max_num_batched_tokens - num_batched_tokens
                if remaining == 0:
                    break
                if not seq.block_table:
                    num_cached_blocks = self.block_manager.can_allocate(seq)
                    if num_cached_blocks == -1:
                        break
                    num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
                else:
                    num_tokens = seq.num_tokens - seq.num_cached_tokens
                if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                    break
                if not seq.block_table:
                    self.block_manager.allocate(seq, num_cached_blocks)
                seq.num_scheduled_tokens = min(num_tokens, remaining)
                num_batched_tokens += seq.num_scheduled_tokens
                if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                    seq.status = SequenceStatus.RUNNING
                    self.waiting.popleft()
                    self.running.append(seq)
                scheduled_seqs.append(seq)

            if scheduled_seqs:
                return False,scheduled_seqs, True

            # decode
            while self.running and len(scheduled_seqs) < self.max_num_seqs:
                seq = self.running.popleft()
                while not self.block_manager.can_append(seq):
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        self.preempt(seq)
                        break
                else:
                    seq.num_scheduled_tokens = 1
                    seq.is_prefill = False
                    self.block_manager.may_append(seq)
                    scheduled_seqs.append(seq)
            assert scheduled_seqs
            self.running.extendleft(reversed(scheduled_seqs))
            return False,scheduled_seqs, False


        
        else:
            while self.running and len(scheduled_seqs) < self.max_num_seqs and num_batched_tokens < self.max_num_batched_tokens:
                seq = self.running.popleft()
                while not self.block_manager.can_append(seq):
                    is_preempt = True
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        self.preempt(seq)
                        break
                else:
                    seq.num_scheduled_tokens = 1
                    seq.is_prefill = False
                    self.block_manager.may_append(seq)
                    scheduled_seqs.append(seq)
                    num_batched_tokens += 1
            self.running.extendleft(reversed(scheduled_seqs))
            is_prefill = False
            if not scheduled_seqs or (not is_preempt and self.max_num_batched_tokens - num_batched_tokens >0) :
                while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
                    seq = self.waiting[0]
                    remaining = self.max_num_batched_tokens - num_batched_tokens
                    if remaining == 0:
                        break
                    if not seq.block_table:
                        num_cached_blocks = self.block_manager.can_allocate(seq)
                        if num_cached_blocks == -1:
                            break
                        num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
                    else:
                        num_tokens = seq.num_tokens - seq.num_cached_tokens
                    if not seq.block_table:
                        self.block_manager.allocate(seq,num_cached_blocks)
                    seq.num_scheduled_tokens = min(num_tokens,remaining)
                    num_batched_tokens += seq.num_scheduled_tokens
                    if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                        seq.status = SequenceStatus.RUNNING
                        self.waiting.popleft()
                        self.running.append(seq)
                    scheduled_seqs.append(seq)
                    is_prefill = True
            assert scheduled_seqs
            return True,scheduled_seqs,is_prefill
                

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        emitted = []
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
            emitted.append((seq.seq_id,token_id,seq.is_finished))
        return emitted
