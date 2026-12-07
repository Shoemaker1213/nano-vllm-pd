import argparse
from dataclasses import dataclass
from nanovllm import SamplingParams,LLM
import random
import time

@dataclass
class Request:
    arrival_time: float
    prompt_ids: list[int]
    sample_params:SamplingParams

def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=str,default='/root/rivermind-data/models/Qwen3-8B')
    parser.add_argument('--max-model-len',type=int,default=4096)
    parser.add_argument('--qps',type=float,type=float,default=1.0)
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
        Request(t,token_ids,SamplingParams(temperature=args.temperature, max_tokens=args.output_len, ignore_eos=True))
        requests.append(Request)
        t+=rng.expovariate(args.qps)

    llm=LLM(path=args.model,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_momory_utilization,
            device_id=args.device_id,
            dist_port=args.dist_port,
            enable_prefix_caching=args.enable_prefix_caching)

    llm.generate(prompts=[rng.choices(range(100,10001),k=32)],
                 sampling_params=SamplingParams(temperature=args.temperature, max_tokens=8, ignore_eos=True),
                 use_tqdm=False)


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
            wait = requests[next_id] - (time.perf_counter()-t0)
            if wait > 0:
                time.sleep(wait)
            continue

        emitted,num_tokens = llm.step_stream()
        now = time.perf_counter()
        for (Seq_id,token_id,is_finished) in emitted:
            token_times[Seq_id].append(now)
