from queue import Empty
from collections import deque
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams
from nanovllm.transfer.ring_buffer import KVTransferBuffer,KVTransferSender,KVTransferReceiver,TransferMeta
import multiprocessing as mp
import time

def prefill_worker(model_path:str,
                   device_id:int , device_port:int,
                   gpu_memory_utilization,
                   max_model_len:int,
                   shm_name: str,
                   num_slots: int,
                   pin_memory: bool,
                   shm_info_queue:mp.Queue,
                   req_queue:mp.Queue,      #prompt列表 (req_id,prompts,sampling_params)
                   output_queue:mp.Queue,
                   free_slot_queue:mp.Queue,
                   ready_queue:mp.Queue,
                   decode_done_evt,
                   ready_evt=None):
    llm= LLMEngine( model_path,
                    device_id=device_id,
                    dist_port=device_port,
                    enforce_eager=True,
                    enable_prefix_caching=False, 
                    enable_chunked_prefill=False, 
                    gpu_memory_utilization=gpu_memory_utilization,
                    max_model_len=max_model_len)
    
    kv_cache = llm.model_runner.kv_cache
    kv,num_hidden_layers,num_kv_blocks,block_size,kv_heads,head_dim = kv_cache.shape
    max_blocks_per_req = (max_model_len+block_size-1) // block_size
    kv_block_shape = (kv,num_hidden_layers,block_size,kv_heads,head_dim)
    buffer = KVTransferBuffer(shm_name,num_slots,max_blocks_per_req,kv_block_shape,dtype=kv_cache.dtype,create=True,pin_memory=pin_memory)
    sender = KVTransferSender(buffer,free_slot_queue,ready_queue,device=kv_cache.device)
    shm_info_queue.put((kv_block_shape,kv_cache.dtype,max_blocks_per_req))
    stop_requested = False
    seq_to_req = {}
    pending_transfer = {}
    while True:
        is_worked = False
        while not stop_requested:
            try: item = req_queue.get_nowait() #req_id 是主控进程分配的全局id    
            except Empty: break
            if item is None:
                stop_requested = True
                break
            is_worked = True
            req_id, prompt, sp = item
            seq_id = llm.add_request(prompt,sp)
            seq_to_req[seq_id] = req_id

        completed = sender.poll_completed()
        if completed:
            is_worked = True
            for req,block_id in completed:
                del_seq = pending_transfer[req]
                llm.scheduler.block_manager.deallocate(del_seq)
                del pending_transfer[req]

        if llm.scheduler.waiting and (llm.scheduler.waiting[0].block_table or 
                                         llm.scheduler.block_manager.can_allocate(llm.scheduler.waiting[0])!=-1):
            is_worked = True
            emitted,num_tokens = llm.step_stream()      #当前p进程runing队列永远为空 所以只会prefill
            now = time.perf_counter()
            # emitted是(seq.seq_id,token_id 本轮prefill的token ,seq.is_finished)列表 num_tokens本轮prefill的总数
            for e in emitted:
                e_seq_id,token_id,is_finished = e
                output_queue.put((seq_to_req[e_seq_id],token_id,now,is_finished))
                if is_finished:
                    seq_to_req.pop(e_seq_id)


        running = llm.scheduler.running
        waiting = llm.scheduler.waiting
        while running:#prefill完成以后送到running 准备发送
            seq = running.popleft()
            req_id = seq_to_req.pop(seq.seq_id)
            meta = TransferMeta(req_id,-1,len(seq.block_table),seq.prompt_token_ids,seq.last_token,seq.temperature,seq.max_tokens,seq.ignore_eos,time.perf_counter())
            pending_transfer[req_id] = seq
            sender.submit_async(kv_cache,seq.block_table,meta)
        if stop_requested and not waiting and not pending_transfer:
            break
        if not is_worked:
            time.sleep(0.0005)
    sender.flush()
    ready_queue.put("STOP")
    decode_done_evt.wait()
    buffer.close(unlink=True)

def decode_worker(model_path:str,
                   device_id:int , device_port:int,
                   gpu_memory_utilization,
                   max_model_len:int,
                   shm_name: str,
                   num_slots: int,
                   pin_memory: bool,
                   shm_info_queue:mp.Queue,
                   req_queue:mp.Queue,      #prompt列表 (req_id,prompts,sampling_params)
                   output_queue:mp.Queue,
                   free_slot_queue:mp.Queue,
                   ready_queue:mp.Queue,
                   decode_done_evt,
                   ready_evt=None):
    item = shm_info_queue.get()
    kv_block_shape, dtype, max_blocks_per_req = item
    
    llm=LLMEngine( model_path,
                   device_id=device_id,
                   dist_port=device_port,
                   enforce_eager=False,
                   enable_prefix_caching=False, 
                   enable_chunked_prefill=False, 
                   gpu_memory_utilization=gpu_memory_utilization,
                   max_model_len=max_model_len)
    kv,num_hidden_layers,block_size,kv_heads,head_dim = kv_block_shape
    buffer = KVTransferBuffer(shm_name,num_slots,max_blocks_per_req,kv_block_shape,dtype,create=False,pin_memory=pin_memory)
    receiver = KVTransferReceiver(buffer,free_slot_queue,ready_queue,device=llm.model_runner.kv_cache.device)
    pending_metas =deque()
    seq_to_req = {}
    stop_received = False
    running = llm.scheduler.running
    waiting = llm.scheduler.waiting
    while True:
        is_worked = False
        while not stop_received:
            meta = receiver.try_get_meta()
            if meta is None:
                break
            if meta == 'STOP':
                stop_received = True
                break
            pending_metas.append(meta)
            is_worked = True
        while pending_metas:
            reserve = max(4, len(llm.scheduler.running))
            meta = pending_metas[0]
            num_free_blocks = llm.scheduler.block_manager.num_free_blocks
            if (running and num_free_blocks >= reserve + meta.num_blocks) or (not running and num_free_blocks >= meta.num_blocks):
                is_worked = True
                pending_metas.popleft()
                dst_block_ids = llm.scheduler.block_manager.allocate_empty_blocks(meta.num_blocks)
                receiver.recv_async(meta,llm.model_runner.kv_cache,dst_block_ids)
            else:
                break
        completed = receiver.poll_ready()
        for meta,block_id in completed:
            is_worked = True
            seq = Sequence(meta.prompt_token_ids,
                           sampling_params=SamplingParams(meta.temperature,meta.max_tokens,meta.ignore_eos))
            seq.status = SequenceStatus.RUNNING
            seq.is_prefill = False
            seq.block_table = block_id
            seq.num_cached_tokens = len(meta.prompt_token_ids)
            seq.append_token(meta.first_token)
            seq_to_req[seq.seq_id] = meta.req_id
            llm.scheduler.running.append(seq)

        if not llm.is_finished():
            emitted, _ = llm.step_stream()
            is_worked = True
            #seq_id,token_id,is_finished = emitted
            now = time.perf_counter()
            for seq_id,token_id,is_finished in emitted:
                output_queue.put((seq_to_req[seq_id], token_id, now, is_finished))
                if is_finished:
                    seq_to_req.pop(seq_id)

        if stop_received and not pending_metas and not receiver.in_flight and llm.is_finished():
            break

        if not is_worked:
            time.sleep(0.0005)
    receiver.flush()
    buffer.close(unlink=False)
    decode_done_evt.set()