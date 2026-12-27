import argparse
from dataclasses import dataclass
import os
from nanovllm import SamplingParams,LLM
import random
import time
import torch
from queue import Empty
import numpy as np
import multiprocessing as mp
from nanovllm.transfer.pd_workers import prefill_worker,decode_worker
from nanovllm.transfer.router import Conductor

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..",
    "models",
    "Qwen3-1.7B",
)

@dataclass
class Request:
    arrival_time: float
    prompt_ids: list[int]
    sample_params:SamplingParams

def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=str,default=DEFAULT_MODEL_PATH)
    parser.add_argument('--max-model-len',type=int,default=4096)
    parser.add_argument('--qps',type=float,default=1.0)
    parser.add_argument('--num-requests',type=int,default=64)
    parser.add_argument('--output-len',type=int,default=128)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--temperature',type=float,default=0.0)
    parser.add_argument('--ttft-slo-ms',type=float,default=500.0)
    parser.add_argument('--tpot-slo-ms',type=float,default=15.0)
    parser.add_argument('--gpu-memory-utilization',type=float,default=0.9)

    parser.add_argument('--prefill-devices',type=str,default='0')
    parser.add_argument('--decode-devices',type=str,default='1')
    parser.add_argument('--base-port',type=int,default=2333)
    parser.add_argument('--num-slots',type=int,default=4)

    parser.add_argument('--flow-control',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--watermark-ratio',type=float,default=0.15)
    parser.add_argument('--enable-tbt-guard',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--trace-file',type=str,default=None)
    parser.add_argument('--trace-time-scale',type=float,default=1.0)
    parser.add_argument('--pin-memory',action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()

def generate_requests(num_requests:int,qps:float,seed:int,args:argparse.Namespace):
    rng=random.Random(seed)    
    t=0.0
    requests=[]
    for _ in range(num_requests):
        random_num = rng.random()
        if random_num < 0.7:
            prompt_len = rng.randint(256,512)
        else:
            prompt_len = rng.randint(1536,2560)
        assert prompt_len + args.output_len <= args.max_model_len
        token_ids = rng.choices(range(100,10001),k=prompt_len)
        req = Request(t,token_ids,SamplingParams(temperature=args.temperature, max_tokens=args.output_len, ignore_eos=True))
        requests.append(req)
        t+=rng.expovariate(args.qps)
    return requests

def check_alive(all_procs:list):
    for procs in all_procs:
        if not procs.is_alive():
            raise RuntimeError


def main():
    args=parse_args()
    model_path = os.path.expanduser(args.model)
    requests = generate_requests(args.num_requests,args.qps,args.seed,args)
    ctx = mp.get_context("spawn")

    prefill_devices = [int(x.strip()) for x in args.prefill_devices.split(",") if x.strip()]
    decode_devices = [int(x.strip()) for x in args.decode_devices.split(",") if x.strip()]
    N = len(prefill_devices)
    M = len(decode_devices)

    ts = int(time.time() * 1000) % 100000
    shm_names = [f"nanovllm_cluster_{os.getpid()}_{ts}_p{i}" for i in range(N)]
    p_shm_info_queues = [ctx.Queue() for i in range(N)]
    d_shm_info_queues = [ctx.Queue() for i in range(M)]
    req_queues = [ctx.Queue() for _ in range(N)]
    output_queue = ctx.Queue()  #req_id token id now_time is_finished
    free_slot_queues = [ctx.Queue() for _ in range(N)]
    ready_queues = [ctx.Queue() for i in range(M)]
    decode_done_evt = [ctx.Event() for i in range(M)]
    status_queue = ctx.Queue()

    for free_slot_queue in free_slot_queues:
        for i in range(args.num_slots):
            free_slot_queue.put(i)
    p_procs=[]
    d_procs=[]
    for i in range(N):
        p_kwargs=dict(
        model_path = model_path,
        device_id = prefill_devices[i] ,
        device_port = args.base_port + i,
        gpu_memory_utilization = args.gpu_memory_utilization,
        max_model_len = args.max_model_len,
        shm_name = shm_names[i],
        num_slots = args.num_slots,
        pin_memory = args.pin_memory,
        shm_info_queue = p_shm_info_queues[i],
        req_queue = req_queues[i],
        output_queue = output_queue,
        free_slot_queue = free_slot_queues[i],
        ready_queue = ready_queues,
        decode_done_evt = decode_done_evt,
        p_id=i, status_queue=status_queue
        )
        p = ctx.Process(target=prefill_worker,kwargs=p_kwargs)
        p_procs.append(p)
    for i in range(M):
        d_kwargs=dict(
        model_path = model_path,
        device_id = decode_devices[i],
        device_port = args.base_port + N + i,
        gpu_memory_utilization = args.gpu_memory_utilization,
        max_model_len = args.max_model_len,
        shm_name = shm_names,
        num_slots = args.num_slots,
        pin_memory = args.pin_memory,
        shm_info_queue = d_shm_info_queues[i],
        req_queue = None,
        output_queue = output_queue,
        free_slot_queue = free_slot_queues,
        ready_queue = ready_queues[i],
        decode_done_evt = decode_done_evt[i],
        d_id=i, status_queue=status_queue)
        d = ctx.Process(target=decode_worker,kwargs=d_kwargs)
        d_procs.append(d)
    all_procs = d_procs + p_procs
    try:
        for proc in all_procs:
            proc.start()
        pd_tokens = {i: [] for i in range(len(requests))}
        pd_times = {i: [] for i in range(len(requests))}
        finished_reqs = set()

        
        shm_info = None
        for p_shm_queue in p_shm_info_queues:
            while True:
                try:
                    shm_info = p_shm_queue.get(timeout=1.0)
                    break
                except Empty:
                    check_alive(all_procs)
        for d_shm_queue in d_shm_info_queues:
            d_shm_queue.put(shm_info)

        conductor = Conductor(N,M,shm_info[0][2],enable_flow_control=args.flow_control,watermark_ratio=args.watermark_ratio,tpot_slo_ms=(args.tpot_slo_ms if args.enable_tbt_guard else 0.0))

        def drain_status():
            while True:
                try:
                    ev = status_queue.get_nowait()
                except Empty:
                    break
                conductor.on_status(ev)


        while True:
            try:
                evt = status_queue.get(timeout=1.0)
            except Empty:
                check_alive(all_procs)
                continue
            conductor.on_status(evt)
            if conductor.all_decodes_ready():
                break

        num_warm_requests = max(M, N) * 3
        for k in range(num_warm_requests):
            dst_d = (k + k // N) % M
            req_queues[k % N].put((-1 - k, [100] * 32, SamplingParams(temperature=0.0, max_tokens=12, ignore_eos=True), dst_d, 0.0))
        num_finished = 0
        while True:
            try:
                req_id, token_id,ts, is_finished = output_queue.get(timeout=1.0)
                if req_id <0 and is_finished:
                    num_finished+=1
                if num_finished >= num_warm_requests:
                    break
            except Empty:
                check_alive(all_procs)
        drain_status()
        for d in conductor.decodes:
            d.ewma_step_ms = 0
        t0 = time.perf_counter()
        next_idx = 0
        while next_idx < len(requests) or conductor.has_pending() or len(finished_reqs) < len(requests):
            drain_status()
            elapsed = time.perf_counter() - t0
            while next_idx < len(requests) and requests[next_idx].arrival_time <= elapsed:
                req = requests[next_idx]
                conductor.enqueue(next_idx, req.prompt_ids, req.sample_params, t0 + req.arrival_time)
                next_idx += 1
            for p_id, payload in conductor.try_dispatch(time.perf_counter()):
                req_queues[p_id].put(payload)
            if next_idx < len(requests):
                wait = requests[next_idx].arrival_time - (time.perf_counter() - t0)
                if wait <= 0:
                    continue
                timeout = min(wait, 0.5)
            else:
                timeout = 0.5
            if conductor.has_pending():
                timeout = min(timeout, 0.005)
            try:
                req_id, token_id, now_time, finished = output_queue.get(timeout=timeout)
            except Empty:
                check_alive(all_procs)
                continue

            if req_id >= 0:
                pd_tokens[req_id].append(token_id)
                pd_times[req_id].append(now_time)
                if finished:
                    finished_reqs.add(req_id)

        for req_queue in req_queues:
            req_queue.put(None)
        total_time = time.perf_counter() - t0
        for proc in all_procs:
            proc.join(30)
        drain_status()
    finally:
        for proc in all_procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        for shm_name in shm_names:
            shm_path = f"/dev/shm/{shm_name}"
            if os.path.exists(shm_path):
                os.remove(shm_path)
    ttfts = []
    tpots = []
    all_itls = []

    slo_met = 0
    ttft_only_fail = 0
    tpot_only_fail = 0
    both_fail = 0

    admission_ms_list = []
    prefill_ms_list = []
    handover_ms_list = []
    d_wait_ms_list = []
    decode_ms_list = []
    p_counts = {i: 0 for i in range(N)}
    d_counts = {j: 0 for j in range(M)}

    n = len(requests)
    for req_id in range(n):
        times = sorted(pd_times[req_id])
        expected_len = requests[req_id].sample_params.max_tokens
        assert len(times) == expected_len, (
            f"req {req_id}: expected {expected_len} tokens, got {len(times)}"
        )

        ttft_ms = (times[0] - (t0 + requests[req_id].arrival_time)) * 1000.0
        itls_ms = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
        tpot_ms = (
            ((times[-1] - times[0]) / (len(times) - 1)) * 1000.0
            if len(times) > 1
            else 0.0
        )

        ttfts.append(ttft_ms)
        all_itls.extend(itls_ms)
        tpots.append(tpot_ms)

        ttft_ok = ttft_ms <= args.ttft_slo_ms
        tpot_ok = tpot_ms <= args.tpot_slo_ms
        if ttft_ok and tpot_ok:
            slo_met += 1
        elif not ttft_ok and tpot_ok:
            ttft_only_fail += 1
        elif ttft_ok and not tpot_ok:
            tpot_only_fail += 1
        else:
            both_fail += 1

        trace = conductor.traces.get(req_id)
        if trace is not None:
            if trace.src_p_id in p_counts:
                p_counts[trace.src_p_id] += 1
            if trace.dst_d_id in d_counts:
                d_counts[trace.dst_d_id] += 1
            if trace.admitted_ts > 0 and trace.arrival_ts > 0:
                admission_ms_list.append(max(0.0, (trace.admitted_ts - trace.arrival_ts) * 1000.0))
            if trace.admitted_ts > 0:
                p_done = trace.prefill_done_ts if trace.prefill_done_ts > 0 else times[0]
                prefill_ms_list.append(max(0.0, (p_done - trace.admitted_ts) * 1000.0))
            if trace.d_start_ts > 0 and trace.prefill_done_ts > 0:
                handover_ms_list.append(max(0.0, (trace.d_start_ts - trace.prefill_done_ts) * 1000.0))
            if trace.d_alloc_ts > 0 and trace.d_recv_ts > 0:
                d_wait_ms_list.append(max(0.0, (trace.d_alloc_ts - trace.d_recv_ts) * 1000.0))
            if trace.d_start_ts > 0 and len(times) > 1:
                decode_ms_list.append(max(0.0, (times[-1] - trace.d_start_ts) * 1000.0))

    total_output_tokens = sum(len(pd_tokens[i]) for i in range(n))
    tok_throughput = total_output_tokens / total_time
    req_throughput = n / total_time
    total_goodput = slo_met / total_time
    num_unique_gpus = len(set(prefill_devices) | set(decode_devices))
    per_gpu_goodput = total_goodput / num_unique_gpus

    def pct(vals):
        if not vals:
            return 0.0, 0.0, 0.0
        p50, p95, p99 = np.percentile(vals, [50, 95, 99])
        return float(p50), float(p95), float(p99)

    ttft_p50, ttft_p95, ttft_p99 = pct(ttfts)
    itl_p50, itl_p95, itl_p99 = pct(all_itls)
    tpot_p50, tpot_p95, tpot_p99 = pct(tpots)

    adm_p50, adm_p95, _ = pct(admission_ms_list)
    pre_p50, pre_p95, _ = pct(prefill_ms_list)
    hov_p50, hov_p95, _ = pct(handover_ms_list)
    dw_p50, dw_p95, _ = pct(d_wait_ms_list)
    dec_p50, dec_p95, _ = pct(decode_ms_list)

    trace_file = getattr(args, "trace_file", None)
    tbt_guard = getattr(args, "enable_tbt_guard", False)
    workload_desc = (
        f"Trace={os.path.basename(trace_file)}, N={n}"
        if trace_file
        else f"Poisson QPS={args.qps}, N={n}, out_len={args.output_len}, seed={args.seed}"
    )

    print("=" * 78)
    print(
        f"{N}P{M}D Cluster Benchmark | Model: {os.path.basename(model_path)} | "
        f"P={prefill_devices} -> D={decode_devices} ({num_unique_gpus} unique GPU, {N + M} workers)"
    )
    print(
        f"FlowCtrl: enabled={args.flow_control}, watermark={args.watermark_ratio:.2f}, "
        f"tbt_guard={tbt_guard} | Transfer: slots={args.num_slots}, pin={args.pin_memory}"
    )
    print(f"Workload: {workload_desc} | SLO: TTFT <= {args.ttft_slo_ms:.1f} ms, TPOT <= {args.tpot_slo_ms:.1f} ms")
    print("-" * 78)
    print(f"TTFT (ms) : p50={ttft_p50:7.2f} | p95={ttft_p95:7.2f} | p99={ttft_p99:7.2f}")
    print(f"ITL  (ms) : p50={itl_p50:7.2f} | p95={itl_p95:7.2f} | p99={itl_p99:7.2f}")
    print(f"TPOT (ms) : p50={tpot_p50:7.2f} | p95={tpot_p95:7.2f} | p99={tpot_p99:7.2f}")
    print("-" * 78)
    print("Stage Breakdown (ms):")
    print(f"  1. Admission Queue  : p50={adm_p50:7.2f} | p95={adm_p95:7.2f}  (throttled={conductor.throttled_events})")
    print(f"  2. Prefill (P)      : p50={pre_p50:7.2f} | p95={pre_p95:7.2f}")
    print(f"  3. KV Handover (P→D): p50={hov_p50:7.2f} | p95={hov_p95:7.2f}  (D-wait p50={dw_p50:6.2f}, p95={dw_p95:6.2f})")
    print(f"  4. Decode (D)       : p50={dec_p50:7.2f} | p95={dec_p95:7.2f}")
    print(f"Routing Counts        : P={p_counts} | D={d_counts}")
    print("-" * 78)
    print(
        f"SLO Breakdown: Met={slo_met}/{n} ({slo_met / n * 100:.1f}%) | "
        f"TTFT-fail={ttft_only_fail / n * 100:.1f}% | "
        f"TPOT-fail={tpot_only_fail / n * 100:.1f}% | "
        f"Both-fail={both_fail / n * 100:.1f}%"
    )
    print(
        f"Total Time: {total_time:.2f} s | "
        f"Output Throughput: {tok_throughput:.1f} tok/s ({req_throughput:.2f} req/s)"
    )
    print(
        f"Goodput   : Total={total_goodput:.2f} req/s | "
        f"Per-GPU({num_unique_gpus})={per_gpu_goodput:.2f} req/s | "
        f"Per-Worker({N + M})={total_goodput / (N + M):.2f} req/s"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()