import argparse
from dataclasses import dataclass
import os
from nanovllm import SamplingParams,LLM
import random
import time
import torch
import numpy as np

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..",
    "models",
    "Qwen3-4B",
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
    parser.add_argument('--enable-prefix-caching',action="store_true")
    parser.add_argument('--device-id',type=int,default=0)
    parser.add_argument('--dist-port',type=int,default=2333)
    parser.add_argument('--gpu-memory-utilization',type=float,default=0.9)
    parser.add_argument('--enable-chunked-prefill',action='store_true')
    parser.add_argument('--max-num-batched-tokens',type=int,default=16384)
    return parser.parse_args()

def main():
    args=parse_args()
    rng=random.Random(args.seed)
    t=0.0
    requests=[]
    for _ in range(args.num_requests):
        random_num=rng.random()
        if random_num < 0.7:
            prompt_len=rng.randint(256,512)
        else:
            prompt_len=rng.randint(1536,2560)
        assert prompt_len+args.output_len <= args.max_model_len
        token_ids=rng.choices(range(100,10001),k=prompt_len)
        req=Request(t,token_ids,SamplingParams(temperature=args.temperature, max_tokens=args.output_len, ignore_eos=True))
        requests.append(req)
        t+=rng.expovariate(args.qps)

    llm=LLM(model=os.path.expanduser(args.model),
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            device_id=args.device_id,
            dist_port=args.dist_port,
            enable_prefix_caching=args.enable_prefix_caching,
            enable_chunked_prefill=args.enable_chunked_prefill,
            max_num_batched_tokens=args.max_num_batched_tokens)

    llm.generate(prompts=[rng.choices(range(100,10001),k=32)],
                 sampling_params=SamplingParams(temperature=args.temperature, max_tokens=8, ignore_eos=True),
                 use_tqdm=False)

    torch.cuda.synchronize()
    t0=time.perf_counter()
    next_id=0
    arrival_abs={}    #记录 seq_id -> t0 + req.arrival_time（理论绝对到达时刻）
    token_times={}    #记录 seq_id -> list[float]（每个产出 token 的时刻列表）

    while next_id < len(requests) or not llm.is_finished():
        elapsed=time.perf_counter()-t0
        while next_id < len(requests) and requests[next_id].arrival_time <= elapsed:
            seq_id=llm.add_request(requests[next_id].prompt_ids,requests[next_id].sample_params)
            arrival_abs[seq_id] = t0 + requests[next_id].arrival_time
            token_times[seq_id] = []
            next_id+=1

        if llm.is_finished():
            wait = requests[next_id].arrival_time - (time.perf_counter()-t0)
            if wait > 0:
                time.sleep(wait)
            continue

        emitted,num_tokens = llm.step_stream()
        now = time.perf_counter()
        for (Seq_id,token_id,is_finished) in emitted:
            token_times[Seq_id].append(now)
    assert len(token_times) == args.num_requests
    for token_time_list in token_times.values():
        assert len(token_time_list) == args.output_len

    #arrival_abs={}    #记录 seq_id -> t0 + req.arrival_time（理论绝对到达时刻）
    #token_times={}    #记录 seq_id -> list[float]（每个产出 token 的时刻列表）
    ttfts=[]
    tpots=[]
    all_itls=[]
    for seq_id,seq_time in token_times.items():
        seq_time = token_times[seq_id]
        ttfts.append((seq_time[0]-arrival_abs[seq_id])*1000)
        tpots.append((seq_time[-1]-seq_time[0])/max(1,len(seq_time)-1)*1000)
        all_itls.extend([(seq_time[i]-seq_time[i-1])*1000 for i in range(1,len(seq_time))])
    total_time=max(ts[-1] for ts in token_times.values()) - t0

    slo_met,tpot_only_fail,ttft_only_fail,both_fail=0,0,0,0

    for (ttft,tpot) in zip(ttfts,tpots):
        if ttft <= args.ttft_slo_ms and tpot <= args.tpot_slo_ms:
            slo_met += 1
        elif ttft <= args.ttft_slo_ms:
            tpot_only_fail+= 1
        elif tpot <= args.tpot_slo_ms:
            ttft_only_fail += 1
        else:
            both_fail += 1

    req_throughput = args.num_requests / total_time
    tok_throughput = args.num_requests * args.output_len / total_time
    goodput = slo_met / total_time

    ttft_p50, ttft_p95, ttft_p99 = np.percentile(ttfts, [50, 95, 99])
    itl_p50, itl_p95, itl_p99 = np.percentile(all_itls, [50, 95, 99]) if all_itls else (0.0, 0.0, 0.0)
    tpot_p50, tpot_p95, tpot_p99 = np.percentile(tpots, [50, 95, 99])

    n = args.num_requests
    print("=" * 60)
    print(f"TTFT (ms):      p50={ttft_p50:7.2f} | p95={ttft_p95:7.2f} | p99={ttft_p99:7.2f}")
    print(f"ITL  (ms):      p50={itl_p50:7.2f} | p95={itl_p95:7.2f} | p99={itl_p99:7.2f}")
    print(f"TPOT (ms):      p50={tpot_p50:7.2f} | p95={tpot_p95:7.2f} | p99={tpot_p99:7.2f}")
    print("-" * 60)
    print(f"SLO Met:        {slo_met:3d}/{n} ({slo_met / n * 100:5.1f}%)")
    print(f"TTFT-only Fail: {ttft_only_fail:3d}/{n} ({ttft_only_fail / n * 100:5.1f}%)")
    print(f"TPOT-only Fail: {tpot_only_fail:3d}/{n} ({tpot_only_fail / n * 100:5.1f}%)")
    print(f"Both Fail:      {both_fail:3d}/{n} ({both_fail / n * 100:5.1f}%)")
    print("-" * 60)
    print(f"Total Time:     {total_time:.2f} s")
    print(f"Throughput:     {req_throughput:.2f} req/s | {tok_throughput:.1f} tok/s")
    print(f"Goodput:        {goodput:.2f} req/s")
    print("=" * 60)

if __name__ == "__main__":
    main()