from collections import deque
from dataclasses import dataclass


@dataclass
class PrefillNodeState:
    p_id: int
    pending_tokens: int =0
    pending_reqs: int =0

@dataclass
class DecodeNodeState:
    d_id: int
    total_blocks: int =0
    reported_free_blocks: int =0
    in_flight_reserved: int =0
    running_reqs: int =0
    ewma_step_ms: float =0.0

    @property
    def effective_free(self) -> int:
        return max(0,self.reported_free_blocks-self.in_flight_reserved)

@dataclass
class ReqTrace:
    req_id: int
    src_p_id: int =-1
    dst_d_id: int =-1
    arrival_ts: float =0.0
    admitted_ts: float =0.0
    p_start_ts: float =0.0
    prefill_done_ts: float =0.0
    d_recv_ts: float =0.0
    d_alloc_ts: float =0.0
    d_start_ts: float =0.0

class Conductor:
    def __init__(
            self,
            num_prefills:int,
            num_decodes:int,
            block_size=256,
            enable_flow_control=True,
            watermark_ratio=0.15,
            tpot_slo_ms=0.0,
            ewma_alpha=0.2
    ):
        self.num_prefills = num_prefills
        self.num_decodes = num_decodes
        self.block_size = block_size
        self.enable_flow_control = enable_flow_control
        self.watermark_ratio = watermark_ratio
        self.tpot_slo_ms = tpot_slo_ms
        self.ewma_alpha = ewma_alpha

        self.prefills = [PrefillNodeState(p_id=i) for i in range(num_prefills)]
        self.decodes = [DecodeNodeState(d_id=j) for j in range(num_decodes)]
        self.admission_queue = deque()  #缓冲区
        self.in_flight_map = {}         #在传输路上的请求 req_id -> (dst_d_id, est_blocks)
        self.traces = {}                #req_id → RequestTrace)
        self.throttled_events = 0       #反压触发计数：统计流控一共拦下了多少次请求。
        self._rr_decode_idx = 0         #各卡的轮询指针

    #将新请求塞入self.admission_queue 并在字典里初始化
    def enqueue(self,req_id:int,prompt_ids:list[int],sampling_params,arrival_ts:float): 
        self.admission_queue.append((req_id,prompt_ids,sampling_params,arrival_ts))
        self.traces[req_id]=ReqTrace(req_id,arrival_ts=arrival_ts)

    def _release_in_flight(self, req_id: int):
        rec = self.in_flight_map.pop(req_id,None)
        if rec is not None:
            dst_d_id , est_blocks = rec #预留的块数
            self.decodes[dst_d_id].in_flight_reserved -= est_blocks
            self.decodes[dst_d_id].in_flight_reserved= max(self.decodes[dst_d_id].in_flight_reserved,0)

    def on_status(self,event:tuple):
        evt = event[0]
        if evt == 'D_INIT': #("D_INIT", d_id, llm.config.num_kvcache_blocks, llm.scheduler.block_manager.num_free_blocks)
            _,d_id,num_kv_caches,num_free_blocks = event
            now_decode = self.decodes[d_id]
            now_decode.total_blocks = num_kv_caches
            now_decode.reported_free_blocks = num_free_blocks
        elif evt == 'P_DONE':
            _,p_id,req_id,prompt_len,is_finished = event
            now_prefill = self.prefills[p_id]
            now_prefill.pending_tokens = max(0,now_prefill.pending_tokens-prompt_len)
            now_prefill.pending_reqs = max(0,now_prefill.pending_reqs-1)
            if is_finished:
                self._release_in_flight(req_id)
        elif evt =='D_ALLOC':
            _,d_id,req_id,num_free_blocks,num_running,arrival_time,p_start,p_done,d_recv,d_alloc = event
            now_decode = self.decodes[d_id]
            now_decode.reported_free_blocks = num_free_blocks
            now_decode.running_reqs = num_running

            self._release_in_flight(req_id)
            Req = self.traces.get(req_id)
            if Req is None:
                return
            Req.arrival_ts = arrival_time
            Req.p_start_ts = p_start
            Req.prefill_done_ts = p_done
            Req.d_recv_ts = d_recv
            Req.d_alloc_ts = d_alloc

        elif evt == 'D_START':
            _,d_id,req_id,d_start = event
            Req =self.traces.get(req_id)
            if Req is None:
                return
            Req.d_start_ts = d_start

        elif evt == 'D_STEP':
            _,d_id,num_free_blocks,num_running,step_ms = event
            now_decode = self.decodes[d_id]
            now_decode.reported_free_blocks = num_free_blocks
            now_decode.running_reqs = num_running
            if now_decode.ewma_step_ms <=0:
                now_decode.ewma_step_ms = step_ms
            else:
                now_decode.ewma_step_ms = now_decode.ewma_step_ms *(1-self.ewma_alpha) +step_ms *self.ewma_alpha

    def _can_admit(self, d: DecodeNodeState, est_blocks: int):
        if d.total_blocks <= 0:
            return False
        if d.running_reqs ==0 and d.in_flight_reserved ==0:
            if d.reported_free_blocks >= est_blocks:
                return True
        watermark = max(4, int(d.total_blocks * self.watermark_ratio))
        if d.effective_free - est_blocks < watermark:
            return False
        if self.tpot_slo_ms > 0 and d.ewma_step_ms >= self.tpot_slo_ms *0.95:
            return False
        return True

    def try_dispatch(self,now:float):
        dispatched = []
        while self.admission_queue:
             #(req_id,prompt_ids,sampling_params,arrival_ts)
            (req_id,prompt_ids,sampling_params,arrival_ts)= self.admission_queue[0]
            est_blocks = (len(prompt_ids) + self.block_size - 1) // self.block_size + 1
            if self.enable_flow_control:
                all_can_admit=[]
                temp_free = -1
                free_max_id = 0
                for d in self.decodes:
                    if self._can_admit(d,est_blocks):
                        all_can_admit.append(d)
                        if d.effective_free > temp_free:
                            free_max_id = d.d_id
                            temp_free = d.effective_free
                        chosen_d_id = free_max_id
                if not all_can_admit:
                    self.throttled_events+= 1
                    break
            else:
                chosen_d_id = self._rr_decode_idx
                self._rr_decode_idx = (self._rr_decode_idx+1)%len(self.decodes)

            min_pending_tokens = self.prefills[0].pending_tokens
            chosen_p_id = 0
            for p in self.prefills:
                if p.pending_tokens < min_pending_tokens:
                    chosen_p_id = p.p_id
                    min_pending_tokens = p.pending_tokens
            P = self.prefills[chosen_p_id]
            D = self.decodes[chosen_d_id]
            (req_id,prompt_ids,sampling_params,arrival_ts) = self.admission_queue.popleft()
            P.pending_tokens += len(prompt_ids)
            P.pending_reqs +=1
            D.in_flight_reserved += est_blocks
            self.in_flight_map[req_id] = (chosen_d_id,est_blocks)
            trace = self.traces[req_id]
            trace.src_p_id = chosen_p_id
            trace.dst_d_id = chosen_d_id
            trace.admitted_ts = now

            dispatched.append((chosen_p_id, (req_id, prompt_ids, sampling_params, chosen_d_id, arrival_ts)))
        return dispatched

    def all_decodes_ready(self) -> bool:
        return all(d.total_blocks > 0 for d in self.decodes)

    def has_pending(self) -> bool:
        return len(self.admission_queue) > 0