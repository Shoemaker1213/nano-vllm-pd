import argparse
import multiprocessing as mp
import os
import time
import torch

from nanovllm.transfer.ring_buffer import (
    KVTransferBuffer,
    KVTransferReceiver,
    KVTransferSender,
    TransferMeta,
)


def make_block_pattern(req_id: int, block_idx: int, num_layers: int, device: torch.device, dtype: torch.dtype):
    """生成每个 (req, block, kv, layer) 唯一的确定性模板，跨进程零拷贝校验逐 bit 一致性。"""
    layers = torch.arange(num_layers, device=device, dtype=torch.float32)
    base = (req_id + 1) * 0.25 + block_idx * 0.03
    k_vals = base + layers * 0.001
    v_vals = -(base + layers * 0.001)
    pat = torch.stack([k_vals, v_vals], dim=0).to(dtype)  # (2, L)
    return pat.view(2, num_layers, 1, 1, 1)


def simulate_gpu_work(a: torch.Tensor, b: torch.Tensor, iters: int):
    """在主计算流上模拟真实 Prefill / Decode 算力，用于测试计算与传输重叠效果。"""
    c = a
    for _ in range(iters):
        c = torch.mm(a, b)
    return c


def prefill_worker(
    shm_name: str,
    num_slots: int,
    pin_memory: bool,
    sync_mode: bool,
    device_id: int,
    num_reqs: int,
    blocks_per_req: int,
    kv_block_shape: tuple[int, ...],
    free_slot_q: mp.Queue,
    ready_q: mp.Queue,
    shm_ready_evt,
    decode_done_evt,
    result_q: mp.Queue,
):
    torch.cuda.set_device(device_id)
    device = torch.device("cuda", device_id)
    dtype = torch.bfloat16
    num_layers = kv_block_shape[1]
    num_total_blocks = 64

    buf = KVTransferBuffer(
        name=shm_name,
        num_slots=num_slots,
        max_blocks_per_slot=blocks_per_req,
        kv_block_shape=kv_block_shape,
        dtype=dtype,
        create=True,
        pin_memory=pin_memory,
    )
    shm_ready_evt.set()

    sender = KVTransferSender(buf, free_slot_q, ready_q, device=device)
    kv_cache = torch.empty((2, num_layers, num_total_blocks, *kv_block_shape[2:]), dtype=dtype, device=device)

    # 模拟计算矩阵（约 ~8-12ms 的 Prefill 计算负载）
    mat_a = torch.randn((2048, 2048), dtype=dtype, device=device)
    mat_b = torch.randn((2048, 2048), dtype=dtype, device=device)

    # 模拟空闲块池，验证块回收不泄漏
    free_blocks = list(range(num_total_blocks))

    # Warmup 1 次（排除 Triton JIT 编译时间）
    warm_blocks = free_blocks[:blocks_per_req]
    kv_cache[:, :, warm_blocks[0]].zero_()
    sender.submit_async(
        kv_cache,
        warm_blocks,
        TransferMeta(
            req_id=-1,
            slot_id=-1,
            num_blocks=blocks_per_req,
            prompt_token_ids=[100, 101],
            first_token=102,
            temperature=0.0,
            max_tokens=16,
            ignore_eos=True,
            prefill_done_ts=time.perf_counter(),
        ),
    )
    sender.flush()      #只管P发完
    # 等 Decode 消化完 warmup 再正式计时
    while free_slot_q.qsize() < num_slots: #等D收完
        time.sleep(0.001)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for r in range(num_reqs):
        # 先回收已完成传输的物理块
        for _, freed in sender.poll_completed():
            free_blocks.extend(freed)
        while len(free_blocks) < blocks_per_req:
            for _, freed in sender.poll_completed():
                free_blocks.extend(freed)
            time.sleep(0.0002)

        # 1. 模拟主计算流做 Prefill 计算 + 写入非连续物理块
        simulate_gpu_work(mat_a, mat_b, iters=30)
        src_blocks = [free_blocks.pop(0) for _ in range(blocks_per_req)]
        # 打乱顺序模拟真实碎片块
        src_blocks.reverse()
        for j, b_id in enumerate(src_blocks):
            pat = make_block_pattern(r, j, num_layers, device, dtype)
            kv_cache[:, :, b_id].copy_(pat.expand_as(kv_cache[:, :, b_id]))

        meta = TransferMeta(
            req_id=r,
            slot_id=-1,
            num_blocks=blocks_per_req,
            prompt_token_ids=[100 + r, 200 + r],
            first_token=300 + r,
            temperature=0.0,
            max_tokens=32,
            ignore_eos=True,
            prefill_done_ts=time.perf_counter(),
        )
        sender.submit_async(kv_cache, src_blocks, meta)

        if sync_mode:
            for _, freed in sender.flush():
                free_blocks.extend(freed)
        else:
            for _, freed in sender.poll_completed():
                free_blocks.extend(freed)

    for _, freed in sender.flush():
        free_blocks.extend(freed)
    torch.cuda.synchronize(device)
    p_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(free_blocks) == num_total_blocks, f"Block leak on Prefill: {len(free_blocks)} != {num_total_blocks}"

    result_q.put({"p_elapsed_ms": p_elapsed_ms})
    decode_done_evt.wait()
    buf.close(unlink=True)


def decode_worker(
    shm_name: str,
    num_slots: int,
    pin_memory: bool,
    sync_mode: bool,
    device_id: int,
    num_reqs: int,
    blocks_per_req: int,
    kv_block_shape: tuple[int, ...],
    free_slot_q: mp.Queue,
    ready_q: mp.Queue,
    shm_ready_evt,
    decode_done_evt,
    result_q: mp.Queue,
):
    shm_ready_evt.wait()
    torch.cuda.set_device(device_id)
    device = torch.device("cuda", device_id)
    dtype = torch.bfloat16
    num_layers = kv_block_shape[1]
    num_total_blocks = 64

    buf = KVTransferBuffer(
        name=shm_name,
        num_slots=num_slots,
        max_blocks_per_slot=blocks_per_req,
        kv_block_shape=kv_block_shape,
        dtype=dtype,
        create=False,
        pin_memory=pin_memory,
    )
    receiver = KVTransferReceiver(buf, free_slot_q, ready_q, device=device)
    kv_cache = torch.zeros((2, num_layers, num_total_blocks, *kv_block_shape[2:]), dtype=dtype, device=device)

    free_blocks = list(range(num_total_blocks))

    # 消费 warmup 请求
    warm_meta = receiver.try_get_meta(block=True, timeout=30.0)
    assert warm_meta is not None and warm_meta.req_id == -1
    warm_dst = free_blocks[:blocks_per_req]
    receiver.recv_async(warm_meta, kv_cache, warm_dst)
    receiver.flush()
    torch.cuda.synchronize(device)

    received_count = 0
    handover_ms_list = []
    t_first = None

    while received_count < num_reqs:
        meta = receiver.try_get_meta(block=False)
        if meta is not None:
            if t_first is None:
                t_first = meta.prefill_done_ts
            dst_blocks = [free_blocks.pop() for _ in range(meta.num_blocks)]
            receiver.recv_async(meta, kv_cache, dst_blocks)
            if sync_mode:
                ready_list = receiver.flush()
            else:
                ready_list = receiver.poll_ready()
        else:
            ready_list = receiver.poll_ready()
            if not ready_list:
                time.sleep(0.0002)

        for done_meta, dst_blocks in ready_list:
            now = time.perf_counter()
            handover_ms_list.append((now - done_meta.prefill_done_ts) * 1000.0)
            # 逐块逐 bit 校验跨进程传输数据 100% 准确
            for j, b_id in enumerate(dst_blocks):
                expected = make_block_pattern(done_meta.req_id, j, num_layers, device, dtype)
                actual = kv_cache[:, :, b_id]
                assert torch.equal(actual, expected.expand_as(actual)), (
                    f"Data mismatch on req {done_meta.req_id}, block idx {j} (phys {b_id})!"
                )
            # 校验完清零并归还块，确保后续请求不会命中残留旧值
            for b_id in dst_blocks:
                kv_cache[:, :, b_id].zero_()
            free_blocks.extend(dst_blocks)
            received_count += 1

    # 收尾确保队列彻底清空
    assert not receiver.in_flight
    e2e_ms = (time.perf_counter() - t_first) * 1000.0
    handover_ms_list.sort()
    p50 = handover_ms_list[len(handover_ms_list) // 2]
    p95 = handover_ms_list[int(len(handover_ms_list) * 0.95)]
    mx = handover_ms_list[-1]

    result_q.put({"e2e_ms": e2e_ms, "p50_ms": p50, "p95_ms": p95, "max_ms": mx})
    buf.close(unlink=False)
    decode_done_evt.set()


def run_case(label: str, num_slots: int, pin_memory: bool, sync_mode: bool, p_dev: int, d_dev: int, num_reqs: int):
    ctx = mp.get_context("spawn")
    free_slot_q = ctx.Queue()
    ready_q = ctx.Queue()
    for i in range(num_slots):
        free_slot_q.put(i)

    shm_ready_evt = ctx.Event()
    decode_done_evt = ctx.Event()
    p_res_q = ctx.Queue()
    d_res_q = ctx.Queue()

    shm_name = f"nanovllm_rb_test_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    # Qwen3-1.7B 尺寸：L=28, block_size=256, H_kv=8, D=128 -> 每块 28 MB, 8 块 = 224 MB
    kv_block_shape = (2, 28, 256, 8, 128)
    blocks_per_req = 8

    common = (shm_name, num_slots, pin_memory, sync_mode)
    p = ctx.Process(
        target=prefill_worker,
        args=(*common, p_dev, num_reqs, blocks_per_req, kv_block_shape, free_slot_q, ready_q, shm_ready_evt, decode_done_evt, p_res_q),
    )
    d = ctx.Process(
        target=decode_worker,
        args=(*common, d_dev, num_reqs, blocks_per_req, kv_block_shape, free_slot_q, ready_q, shm_ready_evt, decode_done_evt, d_res_q),
    )
    p.start()
    d.start()
    p_res = p_res_q.get()
    d_res = d_res_q.get()
    p.join()
    d.join()
    assert p.exitcode == 0 and d.exitcode == 0, f"Worker failed: p={p.exitcode}, d={d.exitcode}"

    print(
        f"[{label}] PASS (bit-exact x{num_reqs}) | "
        f"Prefill Total: {p_res['p_elapsed_ms']:7.1f} ms | "
        f"Handover p50={d_res['p50_ms']:5.2f} ms, p95={d_res['p95_ms']:5.2f} ms, max={d_res['max_ms']:5.2f} ms"
    )
    return p_res, d_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefill-device", type=int, default=0)
    parser.add_argument("--decode-device", type=int, default=0)
    parser.add_argument("--num-reqs", type=int, default=16)
    args = parser.parse_args()

    print(f"Testing cross-process KV transfer (P=cuda:{args.prefill_device} -> D=cuda:{args.decode_device}, {args.num_reqs} reqs x 224 MB)...")
    print("=" * 100)
    v1_p, v1_d = run_case("V1: 1-slot unpinned sync ", num_slots=1, pin_memory=False, sync_mode=True,  p_dev=args.prefill_device, d_dev=args.decode_device, num_reqs=args.num_reqs)
    v2_p, v2_d = run_case("V2: 4-slot pinned   async", num_slots=4, pin_memory=True,  sync_mode=False, p_dev=args.prefill_device, d_dev=args.decode_device, num_reqs=args.num_reqs)
    print("=" * 100)
    print(f"Prefill Pipeline Speedup : {v1_p['p_elapsed_ms'] / v2_p['p_elapsed_ms']:.2f}x")
    print(f"Handover p50 Speedup     : {v1_d['p50_ms'] / v2_d['p50_ms']:.2f}x")


if __name__ == "__main__":
    main()