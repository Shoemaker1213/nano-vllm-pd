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

    parser.add_argument('--prefill-device',type=int,default=0)
    parser.add_argument('--decode-device',type=int,default=1)
    parser.add_argument('--prefill-port',type=int,default=2333)
    parser.add_argument('--decode-port',type=int,default=2334)
    parser.add_argument('--num-slots',type=int,default=4)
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

def main():
    args=parse_args()
    model_path = os.path.expanduser(args.model)
    requests = generate_requests(args.num_requests,args.qps,args.seed,args)
    ctx = mp.get_context("spawn")
    shm_name = f"nanovllm_1p1d_test_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    shm_info_queue = ctx.Queue()
    req_queue = ctx.Queue()
    output_queue = ctx.Queue()  #req_id token id now_time is_finished
    free_slot_queue = ctx.Queue()
    ready_queue = ctx.Queue()
    decode_done_evt = ctx.Event()
    for i in range(args.num_slots):
        free_slot_queue.put(i)
    p_kwargs=dict(
        model_path = model_path,
        device_id = args.prefill_device,
        device_port = args.prefill_port,
        gpu_memory_utilization = args.gpu_memory_utilization,
        max_model_len = args.max_model_len,
        shm_name = shm_name,
        num_slots = args.num_slots,
        pin_memory = args.pin_memory,
        shm_info_queue = shm_info_queue,
        req_queue = req_queue,
        output_queue = output_queue,
        free_slot_queue = free_slot_queue,
        ready_queue = ready_queue,
        decode_done_evt = decode_done_evt,
    )
    d_kwargs=dict(
        model_path = model_path,
        device_id = args.decode_device,
        device_port = args.decode_port,
        gpu_memory_utilization = args.gpu_memory_utilization,
        max_model_len = args.max_model_len,
        shm_name = shm_name,
        num_slots = args.num_slots,
        pin_memory = args.pin_memory,
        shm_info_queue = shm_info_queue,
        req_queue = req_queue,
        output_queue = output_queue,
        free_slot_queue = free_slot_queue,
        ready_queue = ready_queue,
        decode_done_evt = decode_done_evt,
    )

    p = ctx.Process(target=prefill_worker,kwargs=p_kwargs)
    d = ctx.Process(target=decode_worker,kwargs=d_kwargs)
    p.start()
    d.start()
    try:
        pd_tokens = {i: [] for i in range(len(requests))}
        pd_times = {i: [] for i in range(len(requests))}
        finished_reqs = set()

        req_queue.put((-1, [100] * 32, SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)))
        while True:
            try:
                req_id, token_id,ts, is_finished = output_queue.get(timeout=1.0)
                if req_id == -1 and is_finished:
                    break
            except Empty:
                if not p.is_alive() or not d.is_alive():
                    raise RuntimeError(f"Worker crashed: P={p.exitcode}, D={d.exitcode}")
        t0 = time.perf_counter()
        next_idx = 0
        while next_idx < len(requests) or len(finished_reqs) < len(requests):
            elapsed = time.perf_counter() - t0
            while next_idx < len(requests) and requests[next_idx].arrival_time <= elapsed:
                req = requests[next_idx]
                req_queue.put((next_idx,req.prompt_ids,req.sample_params))
                next_idx += 1
            if next_idx < len(requests):
                wait = requests[next_idx].arrival_time - (time.perf_counter() - t0)
                if wait <= 0:
                    continue
                timeout = min(wait, 0.5)
            else:
                timeout = 0.5

            try:
                req_id, token_id, now_time, finished = output_queue.get(timeout=timeout)
            except Empty:
                if not p.is_alive() or not d.is_alive():
                    raise RuntimeError(f"Worker crashed: P={p.exitcode}, D={d.exitcode}")
                continue

            if req_id >= 0:
                pd_tokens[req_id].append(token_id)
                pd_times[req_id].append(now_time)
                if finished:
                    finished_reqs.add(req_id)

        req_queue.put(None)
        total_time = time.perf_counter() - t0
        p.join(timeout=30)
        d.join(timeout=30)
    finally:
        for proc in (p, d):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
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

    for req_id in range(len(requests)):
        times = sorted(pd_times[req_id])
        assert len(times) == args.output_len, (
            f"req {req_id}: expected {args.output_len} tokens, got {len(times)}"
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

    n = len(requests)
    total_output_tokens = sum(len(pd_tokens[i]) for i in range(n))
    tok_throughput = total_output_tokens / total_time
    req_throughput = n / total_time
    total_goodput = slo_met / total_time
    num_gpus = 1 if args.prefill_device == args.decode_device else 2
    per_gpu_goodput = total_goodput / num_gpus

    ttft_p50, ttft_p95, ttft_p99 = np.percentile(ttfts, [50, 95, 99])
    itl_p50, itl_p95, itl_p99 = (
        np.percentile(all_itls, [50, 95, 99]) if all_itls else (0.0, 0.0, 0.0)
    )
    tpot_p50, tpot_p95, tpot_p99 = np.percentile(tpots, [50, 95, 99])

    print("=" * 72)
    print(
        f"1P1D Benchmark | Model: {os.path.basename(model_path)} | "
        f"P=cuda:{args.prefill_device} -> D=cuda:{args.decode_device} ({num_gpus} GPU)"
    )
    print(
        f"Transfer: slots={args.num_slots}, pin_memory={args.pin_memory} | "
        f"Workload: QPS={args.qps}, N={n}, out_len={args.output_len}, seed={args.seed}"
    )
    print(
        f"SLO: TTFT <= {args.ttft_slo_ms:.1f} ms, TPOT <= {args.tpot_slo_ms:.1f} ms"
    )
    print("-" * 72)
    print(f"TTFT (ms) : p50={ttft_p50:7.2f} | p95={ttft_p95:7.2f} | p99={ttft_p99:7.2f}")
    print(f"ITL  (ms) : p50={itl_p50:7.2f} | p95={itl_p95:7.2f} | p99={itl_p99:7.2f}")
    print(f"TPOT (ms) : p50={tpot_p50:7.2f} | p95={tpot_p95:7.2f} | p99={tpot_p99:7.2f}")
    print("-" * 72)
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
        f"Per-GPU={per_gpu_goodput:.2f} req/s"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()