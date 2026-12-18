from collections import deque
from dataclasses import dataclass
import os
import torch
import math
from multiprocessing.shared_memory import SharedMemory
import multiprocessing as mp
from nanovllm.transfer.pack_kernels import pack_kv_blocks, unpack_kv_blocks
from queue import Empty


@dataclass
class TransferMeta():
    req_id:int      #请求标识
    slot_id:int     #ring_buffer槽位
    num_blocks:int  #本次传输块数
    prompt_token_ids:list[int] #原始prompt token列表
    first_token:int #prefill第一个输出的toekn
    temperature: float
    max_tokens: int
    ignore_eos: bool
    prefill_done_ts: float = 0.0

class KVTransferBuffer(): #存数据的块 多进程共享的
    def __init__(self,
                 name : str,
                 num_slots : int,
                 max_blocks_per_slot : int,
                 kv_block_shape : tuple[int,...],
                 dtype : torch.dtype,
                 create : bool,
                 pin_memory : bool =True
                 ): 
        self.name = name
        self.num_slots = num_slots
        self.max_blocks_per_slot = max_blocks_per_slot
        self.kv_block_shape = kv_block_shape
        self.dtype = dtype
        self._pinned = False
        self._close = False

        total_bytes = num_slots * max_blocks_per_slot * math.prod(kv_block_shape) * dtype.itemsize
        self.shm = SharedMemory(name=name, create=create, size=total_bytes if create else 0)        #分配一块共享内存
        raw_tensor = torch.frombuffer(self.shm.buf,dtype=torch.uint8).view(dtype=dtype)             #将该内存定义为存放unit8->dtype的tensor
        self.slots = raw_tensor.view(num_slots,max_blocks_per_slot,*kv_block_shape)
        if pin_memory:              #需要锁
            ptr = self.slots.data_ptr()
            self._ptr = ptr
            nbytes = total_bytes
            err = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0)
            assert int(err) == 0
            self._pinned=True

    def slot(self,slot_id,num_blocks):
        assert 0 <= slot_id < self.num_slots and 0 <= num_blocks <= self.max_blocks_per_slot
        return self.slots[slot_id,:num_blocks]

    def close(self,unlink=False):
        if self._close:
            return
        if self._pinned:
            err = torch.cuda.cudart().cudaHostUnregister(self._ptr)
            assert int(err)==0 
        del self.slots
        self.shm.close()
        if unlink:
            self.shm.unlink()
        self._close = True

class KVTransferSender():
    def __init__(self,
                 buffer :KVTransferBuffer,
                 free_slot_queue :mp.Queue,
                 ready_queue : mp.Queue,
                 device ):
        if device is None:
            device = torch.device('cuda',torch.cuda.current_device())
        if isinstance(device,int):
            device = torch.device('cuda',device)
        self.device = device
        self.buffer = buffer
        self.free_slot_queue = free_slot_queue
        self.ready_queue = ready_queue
        self.transfer_stream = torch.cuda.Stream(device=device)
        self.staging_gpu = torch.empty(size=(buffer.max_blocks_per_slot,*buffer.kv_block_shape),device=device,dtype=buffer.dtype)
        self.in_flight = deque()

    def submit_async(self,kv_cahce:torch.Tensor,src_block_ids:list[int],meta:TransferMeta):
        slot_id = self.free_slot_queue.get() #从传输的buffer找到第一个空闲的slot号
        src_blocks_tensor = torch.tensor(src_block_ids,dtype=torch.int32, device=self.device)
        meta.slot_id = slot_id  #把空闲的slot号传给meta
        meta.num_blocks = len(src_block_ids) #把需要的blocks传给meta
        compute_stream = torch.cuda.current_stream(device=self.device)
        with torch.cuda.stream(self.transfer_stream):
            self.transfer_stream.wait_stream(compute_stream) #等待compute流完成
            if meta.num_blocks > 0:
                packed = pack_kv_blocks(kv_cahce,src_blocks_tensor,out=self.staging_gpu) #将零散的的物理块整合到一起
                self.buffer.slot(slot_id,meta.num_blocks).copy_(packed,non_blocking=True)#复制
            done_event = torch.cuda.Event()
            done_event.record(self.transfer_stream) #做完再把done_event 从False转到True
        self.in_flight.append((meta, list(src_block_ids),src_blocks_tensor, done_event))

    def poll_completed(self):
        completed = []
        while self.in_flight and self.in_flight[0][-1].query():
            now_flight = self.in_flight[0]
            self.in_flight.popleft()
            meta = now_flight[0]
            src_block_ids = now_flight[1]
            self.ready_queue.put(meta)
            completed.append((meta.req_id, src_block_ids))
        return completed

    def flush(self):
        completed = []
        while self.in_flight:
            meta, src_block_ids, _, done_event = self.in_flight.popleft()
            done_event.synchronize()
            self.ready_queue.put(meta)
            completed.append((meta.req_id, src_block_ids))
        return completed

class KVTransferReceiver():
    def __init__(self,
                 buffer :KVTransferBuffer,
                 free_slot_queue :mp.Queue,
                 ready_queue : mp.Queue,
                 device):
        if device is None:
            device = torch.device('cuda',torch.cuda.current_device())
        if isinstance(device,int):
            device = torch.device('cuda',device)
        self.device = device
        self.buffer = buffer
        self.free_slot_queue = free_slot_queue
        self.ready_queue = ready_queue
        self.transfer_stream = torch.cuda.Stream(device=device)
        self.staging_gpu = torch.empty(size=(buffer.max_blocks_per_slot,*buffer.kv_block_shape),dtype=buffer.dtype,device=device)
        self.in_flight = deque()

    def try_get_meta(self,block=False,timeout=0.0):
        try: return self.ready_queue.get(block=block, timeout=timeout)
        except Empty: return None

    def recv_async(self,meta:TransferMeta,kv_cache:torch.Tensor,dst_block_ids:list[int]):
        dst_block_ids_tesnor = torch.tensor(dst_block_ids,dtype=torch.int32,device=self.device)
        with torch.cuda.stream(self.transfer_stream):
            if meta.num_blocks > 0:
                packed = self.staging_gpu[:meta.num_blocks]
                packed.copy_(self.buffer.slot(meta.slot_id, meta.num_blocks), non_blocking=True)
                dst_block_ids_tesnor.record_stream(self.transfer_stream)
                assert len(dst_block_ids) == meta.num_blocks
                unpack_kv_blocks(packed,kv_cache,dst_block_ids_tesnor)
            done_event = torch.cuda.Event()
            done_event.record(self.transfer_stream)
        self.in_flight.append((meta, list(dst_block_ids), dst_block_ids_tesnor, done_event))

    def poll_ready(self):
        completed = []
        while self.in_flight and self.in_flight[0][-1].query():
            meta, dst_block_ids, dst_block_ids_tesnor, done_event = self.in_flight[0]
            self.in_flight.popleft()
            self.free_slot_queue.put(meta.slot_id)
            completed.append((meta, dst_block_ids))
        return completed
    
    def flush(self):
        completed = []
        while self.in_flight:
            meta, dst_block_ids, _, done_event = self.in_flight.popleft()
            done_event.synchronize()
            self.free_slot_queue.put(meta.slot_id)
            completed.append((meta, dst_block_ids))
        return completed