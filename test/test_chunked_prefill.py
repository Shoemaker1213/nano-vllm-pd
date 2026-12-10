import argparse
import multiprocessing as mp
import os
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams


def build_prompts(model_path: str) -> list[list[int]]:
    """构造「短(~200) -> 长(~1500) -> 短(~300)」3 条真实文本，强制触发多轮 Decode+Prefill 混批。"""
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

    base_para = (
        "PagedAttention manages KV cache in fixed-size blocks so memory is not wasted "
        "by fragmentation and can be shared across requests with common prefixes. "
    )

    specs = [
        (8, "In one short sentence, what is the capital of France?"),
        (65, "Based on the text above, explain in two sentences what PagedAttention does."),
        (12, "List the first five prime numbers separated by commas."),
    ]

    prompts = []
    for repeat, question in specs:
        content = (base_para * repeat) + "\nQuestion: " + question
        chat_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        token_ids = tokenizer.encode(chat_text)
        prompts.append(token_ids)
    return prompts


def run_once(
    model_path: str,
    prompts: list[list[int]],
    enable_chunked_prefill: bool,
    max_num_batched_tokens: int,
    dist_port: int,
    gpu_mem_util: float,
    max_tokens: int,
    out_queue: mp.Queue,
):
    llm = LLM(
        model=model_path,
        max_model_len=4096,
        gpu_memory_utilization=gpu_mem_util,
        enable_prefix_caching=False,
        enable_chunked_prefill=enable_chunked_prefill,
        max_num_batched_tokens=max_num_batched_tokens,
        dist_port=dist_port,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    out_queue.put(outputs)


def run_in_subprocess(ctx, **kwargs):
    q = ctx.Queue()
    p = ctx.Process(target=run_once, kwargs={**kwargs, "out_queue": q})
    p.start()
    outputs = q.get()
    p.join()
    assert p.exitcode == 0, f"Subprocess exited with code {p.exitcode}"
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..",
    "models",
    "Qwen3-4B",
))
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    args = parser.parse_args()

    prompts = build_prompts(args.model)
    print(f"Prompt token lengths: {[len(p) for p in prompts]}")

    ctx = mp.get_context("spawn")

    print("\n[1/2] Running baseline (enable_chunked_prefill=False, budget=16384)...")
    base_outputs = run_in_subprocess(
        ctx,
        model_path=args.model,
        prompts=prompts,
        enable_chunked_prefill=False,
        max_num_batched_tokens=16384,
        dist_port=2333,
        gpu_mem_util=args.gpu_memory_utilization,
        max_tokens=args.max_tokens,
    )

    print(f"[2/2] Running chunked  (enable_chunked_prefill=True,  budget={args.budget})...")
    chunked_outputs = run_in_subprocess(
        ctx,
        model_path=args.model,
        prompts=prompts,
        enable_chunked_prefill=True,
        max_num_batched_tokens=args.budget,
        dist_port=2334,
        gpu_mem_util=args.gpu_memory_utilization,
        max_tokens=args.max_tokens,
    )

    print("\n" + "=" * 60)
    all_exact = True
    for i, (b, c) in enumerate(zip(base_outputs, chunked_outputs)):
        b_ids, c_ids = b["token_ids"], c["token_ids"]
        exact = b_ids == c_ids
        all_exact = all_exact and exact
        first_diff = next((k for k, (x, y) in enumerate(zip(b_ids, c_ids)) if x != y), None)
        status = "EXACT MATCH" if exact else f"FIRST DIFF AT TOKEN {first_diff}/{len(b_ids)}"
        print(f"Prompt {i} (len={len(prompts[i])}): {status}")
        print(f"  base   : {b['text']!r}")
        print(f"  chunked: {c['text']!r}")
    print("=" * 60)
    print("RESULT:", "ALL EXACT MATCH (PASS)" if all_exact else "DIFF FOUND (check above)")


if __name__ == "__main__":
    main()