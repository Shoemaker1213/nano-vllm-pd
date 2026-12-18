import argparse
import inspect
import multiprocessing as mp
import os
from queue import Empty
import time
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams
from nanovllm.transfer.pd_workers import decode_worker, prefill_worker


def build_test_cases(model_path: str, max_tokens: int):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    para = (
        "Disaggregated serving separates prefill and decode onto distinct GPUs so that "
        "long prompt prefill bursts never stall ongoing decode steps or violate strict TPOT SLOs. "
    )

    def encode_chat(content: str) -> list[int]:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer.encode(text)

    # Prompt 0: 短 (~200 tokens)
    p0 = encode_chat((para * 6) + "\nQuestion: What is the capital of France? Answer briefly.")

    # Prompt 1: 严格构造 len == 512 (256 * 2 整块边界!)
    q1 = "\nQuestion: List the first five prime numbers."
    p1_long = encode_chat((para * 35) + q1)
    assert len(p1_long) >= 512
    tail_keep = 64
    p1 = p1_long[: 512 - tail_keep] + p1_long[-tail_keep:]
    assert len(p1) == 512

    # Prompt 2: 长 (~1200 tokens, 跨 5 个 block)
    p2 = encode_chat((para * 50) + "\nQuestion: Summarize the main idea of the text in two sentences.")

    # Prompt 3: max_tokens=1 边界 (Prefill 当场结束，无需传 KV 给 Decode)
    p3 = encode_chat((para * 4) + "\nQuestion: Reply with one word: Yes or No.")

    prompts = [p0, p1, p2, p3]
    sps = [
        SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
        SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
        SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
        SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
    ]
    return tokenizer, prompts, sps


def _run_baseline_child(model_path, prompts, sps, device_id, gpu_mem_util, max_model_len, out_q):
    llm = LLM(
        model=model_path,
        device_id=device_id,
        dist_port=2333,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
    )
    outputs = llm.generate(prompts, sps, use_tqdm=False)
    out_q.put(outputs)


def run_baseline(ctx, model_path, prompts, sps, device_id, gpu_mem_util, max_model_len):
    q = ctx.Queue()
    p = ctx.Process(
        target=_run_baseline_child,
        args=(model_path, prompts, sps, device_id, gpu_mem_util, max_model_len, q),
    )
    p.start()
    outputs = q.get()
    p.join()
    assert p.exitcode == 0, f"Baseline exited with code {p.exitcode}"
    return outputs


def run_1p1d(ctx, model_path, prompts, sps, p_dev, d_dev, gpu_mem_util, max_model_len, num_slots):
    shm_name = f"nanovllm_1p1d_test_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    shm_info_queue = ctx.Queue()
    req_queue = ctx.Queue()
    output_queue = ctx.Queue()
    free_slot_queue = ctx.Queue()
    ready_queue = ctx.Queue()
    decode_done_evt = ctx.Event()

    for i in range(num_slots):
        free_slot_queue.put(i)

    p_kwargs = dict(
        model_path=model_path,
        device_id=p_dev,
        device_port=2335,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        shm_name=shm_name,
        num_slots=num_slots,
        pin_memory=True,
        shm_info_queue=shm_info_queue,
        req_queue=req_queue,
        output_queue=output_queue,
        free_slot_queue=free_slot_queue,
        ready_queue=ready_queue,
        decode_done_evt=decode_done_evt,
    )

    d_kwargs = dict(
        model_path=model_path,
        device_id=d_dev,
        device_port=2336,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        shm_name=shm_name,
        num_slots=num_slots,
        pin_memory=True,
        shm_info_queue=shm_info_queue,
        output_queue=output_queue,
        free_slot_queue=free_slot_queue,
        ready_queue=ready_queue,
        decode_done_evt=decode_done_evt,
    )
    # 兼容 decode_worker 是否保留了未使用的 req_queue 形参
    if "req_queue" in inspect.signature(decode_worker).parameters:
        d_kwargs["req_queue"] = req_queue

    p = ctx.Process(target=prefill_worker, kwargs=p_kwargs)
    d = ctx.Process(target=decode_worker, kwargs=d_kwargs)
    p.start()
    d.start()

    for req_id, (prompt, sp) in enumerate(zip(prompts, sps)):
        req_queue.put((req_id, prompt, sp))
    req_queue.put(None)  # 停止哨兵

    pd_tokens = {i: [] for i in range(len(prompts))}
    pd_times = {i: [] for i in range(len(prompts))}
    finished_reqs = set()

    while len(finished_reqs) < len(prompts):
        try:
            req_id, token_id, ts, is_finished = output_queue.get(timeout=1.0)
            pd_tokens[req_id].append(token_id)
            pd_times[req_id].append(ts)
            if is_finished:
                finished_reqs.add(req_id)
        except Empty:
            if not p.is_alive() and p.exitcode not in (None, 0):
                raise RuntimeError(f"prefill_worker crashed with exitcode={p.exitcode}")
            if not d.is_alive() and d.exitcode not in (None, 0):
                raise RuntimeError(f"decode_worker crashed with exitcode={d.exitcode}")

    p.join(timeout=30)
    d.join(timeout=30)
    assert p.exitcode == 0, f"prefill_worker exited with code {p.exitcode}"
    assert d.exitcode == 0, f"decode_worker exited with code {d.exitcode}"
    return pd_tokens, pd_times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="本地 Qwen3-1.7B（单卡5080）或 Qwen3-8B（双卡）路径")
    parser.add_argument("--prefill-device", type=int, default=0)
    parser.add_argument("--decode-device", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.38)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--num-slots", type=int, default=4)
    args = parser.parse_args()

    tokenizer, prompts, sps = build_test_cases(args.model, args.max_tokens)
    print(f"Prompt token lengths: {[len(p) for p in prompts]} (Prompt 1 = 512 exact block boundary!)")

    ctx = mp.get_context("spawn")

    print("\n[1/2] Running single-GPU baseline...")
    base_outputs = run_baseline(
        ctx, args.model, prompts, sps, args.prefill_device, args.gpu_memory_utilization, args.max_model_len
    )

    print(f"[2/2] Running 1P1D (P=cuda:{args.prefill_device} -> D=cuda:{args.decode_device})...")
    pd_tokens, pd_times = run_1p1d(
        ctx, args.model, prompts, sps, args.prefill_device, args.decode_device,
        args.gpu_memory_utilization, args.max_model_len, args.num_slots,
    )

    print("\n" + "=" * 72)
    all_exact = True
    for i, base_out in enumerate(base_outputs):
        b_ids = base_out["token_ids"]
        p_ids = pd_tokens[i]
        exact = (b_ids == p_ids)
        all_exact = all_exact and exact
        first_diff = next((k for k, (x, y) in enumerate(zip(b_ids, p_ids)) if x != y), None)
        if exact:
            status = f"EXACT MATCH ({len(p_ids)}/{len(b_ids)} tokens)"
        else:
            status = f"DIFF at token {first_diff} (pd_len={len(p_ids)}, base_len={len(b_ids)})"
        print(f"Prompt {i} (len={len(prompts[i])}, max_tok={sps[i].max_tokens}): {status}")
        print(f"  base: {base_out['text']!r}")
        print(f"  1P1D: {tokenizer.decode(p_ids)!r}")
    print("=" * 72)
    print("RESULT:", "ALL EXACT MATCH (1P1D PASS!)" if all_exact else "MISMATCH FOUND (check above)")
    assert all_exact, "1P1D output did not match single-GPU baseline!"


if __name__ == "__main__":
    main()