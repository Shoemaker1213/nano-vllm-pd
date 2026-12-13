import time
import torch

from nanovllm.transfer.pack_kernels import pack_kv_blocks, unpack_kv_blocks


def run_correctness_tests():
    print("[1/2] Running >4.5GB correctness & int64-overflow tests...")
    # 2 * 36 * 128 * 256 * 8 * 128 = 2,415,919,104 elements (> int32 max 2,147,483,647)
    # BF16 = 4.5 GB VRAM
    shape = (2, 36, 128, 256, 8, 128)
    kv_cache = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    kv_cache.uniform_(-1.0, 1.0)

    src_ids = [127, 3, 98, 17, 64, 120, 0, 55]
    dst_ids = [10, 126, 2, 80, 101, 45, 7, 111]
    sentinel_id = 60

    src_backup = [kv_cache[:, :, b].clone() for b in src_ids]
    sentinel_backup = kv_cache[:, :, sentinel_id].clone()

    # Case 1: out=None + Python list block_ids
    packed = pack_kv_blocks(kv_cache, src_ids)
    assert packed.shape == (len(src_ids), 2, 36, 256, 8, 128)
    unpack_kv_blocks(packed, kv_cache, dst_ids)
    torch.cuda.synchronize()

    for i, dst_b in enumerate(dst_ids):
        assert torch.equal(kv_cache[:, :, dst_b], src_backup[i]), f"Case 1 mismatch at dst block {dst_b}"
    assert torch.equal(kv_cache[:, :, sentinel_id], sentinel_backup), "Sentinel block was corrupted in Case 1!"
    print("  - Case 1 (out=None, list block_ids, >4.5GB): PASS")

    # Case 2: preallocated staging buffer reuse + GPU tensor block_ids
    for dst_b in dst_ids:
        kv_cache[:, :, dst_b].zero_()
    staging_gpu = torch.empty((16, 2, 36, 256, 8, 128), dtype=torch.bfloat16, device="cuda")
    src_ids_t = torch.tensor(src_ids, dtype=torch.int32, device="cuda")
    dst_ids_t = torch.tensor(dst_ids, dtype=torch.int32, device="cuda")

    packed2 = pack_kv_blocks(kv_cache, src_ids_t, out=staging_gpu)
    assert packed2.data_ptr() == staging_gpu.data_ptr(), "Did not reuse preallocated staging buffer!"
    assert packed2.shape[0] == len(src_ids)
    unpack_kv_blocks(packed2, kv_cache, dst_ids_t)
    torch.cuda.synchronize()

    for i, dst_b in enumerate(dst_ids):
        assert torch.equal(kv_cache[:, :, dst_b], src_backup[i]), f"Case 2 mismatch at dst block {dst_b}"
    assert torch.equal(kv_cache[:, :, sentinel_id], sentinel_backup), "Sentinel block was corrupted in Case 2!"
    print("  - Case 2 (reused out buffer, GPU tensor ids): PASS")

    # Case 3: empty block_ids (Phase 4 full prefix-cache hit edge case)
    empty_packed = pack_kv_blocks(kv_cache, [])
    assert empty_packed.shape[0] == 0
    unpack_kv_blocks(empty_packed, kv_cache, [])
    torch.cuda.synchronize()
    print("  - Case 3 (empty block_ids=[]):                PASS")

    return kv_cache, staging_gpu, src_ids, dst_ids, src_ids_t, dst_ids_t


def run_benchmark(kv_cache, staging_gpu, src_ids, dst_ids, src_ids_t, dst_ids_t):
    print("\n[2/2] Running 8-block (288 MB) transfer microbenchmark...")
    B = len(src_ids)
    L = kv_cache.shape[1]
    bytes_payload = B * 2 * L * 256 * 8 * 128 * kv_cache.element_size()
    mb_payload = bytes_payload / (1024 ** 2)

    host_pinned = torch.empty((B, 2, L, 256, 8, 128), dtype=kv_cache.dtype, pin_memory=True)

    # Warmup
    for _ in range(3):
        p = pack_kv_blocks(kv_cache, src_ids_t, out=staging_gpu) 
        host_pinned.copy_(p, non_blocking=True)
        p.copy_(host_pinned, non_blocking=True)
        unpack_kv_blocks(p, kv_cache, dst_ids_t)
    torch.cuda.synchronize()

    iters = 10

    # A. Pure Triton Pack
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        p = pack_kv_blocks(kv_cache, src_ids_t, out=staging_gpu)
    end.record()
    torch.cuda.synchronize()
    pack_ms = start.elapsed_time(end) / iters
    pack_bw = (2 * bytes_payload) / (pack_ms * 1e-3) / 1e9  # read + write

    # B. Pure Triton Unpack
    start.record()
    for _ in range(iters):
        unpack_kv_blocks(p, kv_cache, dst_ids_t)
    end.record()
    torch.cuda.synchronize()
    unpack_ms = start.elapsed_time(end) / iters
    unpack_bw = (2 * bytes_payload) / (unpack_ms * 1e-3) / 1e9

    # C. Naive: 576 scattered D2H + 576 scattered H2D
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        for i, b in enumerate(src_ids):
            for kv in range(2):
                for l in range(L):
                    host_pinned[i, kv, l].copy_(kv_cache[kv, l, b], non_blocking=True)
        for i, b in enumerate(dst_ids):
            for kv in range(2):
                for l in range(L):
                    kv_cache[kv, l, b].copy_(host_pinned[i, kv, l], non_blocking=True)
    torch.cuda.synchronize()
    naive_ms = (time.perf_counter() - t0) * 1000 / iters

    # D. Optimized: Triton Pack + 1x D2H + 1x H2D + Triton Unpack
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        p = pack_kv_blocks(kv_cache, src_ids_t, out=staging_gpu)
        host_pinned.copy_(p, non_blocking=True)
        p.copy_(host_pinned, non_blocking=True)
        unpack_kv_blocks(p, kv_cache, dst_ids_t)
    torch.cuda.synchronize()
    opt_ms = (time.perf_counter() - t0) * 1000 / iters

    print("=" * 64)
    print(f"Payload: {B} blocks = {mb_payload:.1f} MB (one-way)")
    print(f"  Triton Pack   only : {pack_ms:6.3f} ms  ({pack_bw:6.1f} GB/s HBM/GDDR)")
    print(f"  Triton Unpack only : {unpack_ms:6.3f} ms  ({unpack_bw:6.1f} GB/s HBM/GDDR)")
    print("-" * 64)
    print(f"  Naive  (1152 scattered copies): {naive_ms:7.2f} ms")
    print(f"  Opt    (Pack + 2x DMA + Unpack): {opt_ms:7.2f} ms")
    print(f"  Speedup                        : {naive_ms / opt_ms:6.2f}x")
    print("=" * 64)


if __name__ == "__main__":
    args = run_correctness_tests()
    run_benchmark(*args)