from nanovllm.sampling_params import SamplingParams
from nanovllm.transfer.router import Conductor


def test_init_and_unready_guard():
    c = Conductor(num_prefills=2, num_decodes=2, block_size=256, enable_flow_control=True)
    assert not c.all_decodes_ready()
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    c.enqueue(0, [1] * 256, sp, arrival_ts=1.0)
    # D 尚未上报 D_INIT，绝不能放行
    assert c.try_dispatch(1.0) == []
    assert c.has_pending()

    c.on_status(("D_INIT", 0, 100, 100))
    assert not c.all_decodes_ready()
    c.on_status(("D_INIT", 1, 100, 100))
    assert c.all_decodes_ready()
    out = c.try_dispatch(1.1)
    assert len(out) == 1 and not c.has_pending()
    print("[Case 1] D_INIT & unready guard: PASS")


def test_load_balancing_2p2d():
    c = Conductor(num_prefills=2, num_decodes=2, block_size=256, enable_flow_control=True)
    c.on_status(("D_INIT", 0, 100, 100))
    c.on_status(("D_INIT", 1, 100, 80))
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    # Req 0: 超长 2048 tok -> 去 P0 (tokens=0) & D0 (free=100 > 80)
    c.enqueue(0, [1] * 2048, sp, 1.0)
    d0 = c.try_dispatch(1.0)
    assert d0[0][0] == 0 and d0[0][1][3] == 0  # p_id=0, dst_d_id=0
    assert c.prefills[0].pending_tokens == 2048
    assert c.decodes[0].in_flight_reserved == 9  # 2048/256 + 1

    # Req 1 & Req 2 (各 256 tok): 均应避开忙碌的 P0，连发给 P1！
    c.enqueue(1, [1] * 256, sp, 1.1)
    c.enqueue(2, [1] * 256, sp, 1.2)
    d12 = c.try_dispatch(1.2)
    assert [x[0] for x in d12] == [1, 1], f"Expected both on P1, got {[x[0] for x in d12]}"
    assert c.prefills[1].pending_tokens == 512
    print("[Case 2] 2P2D token-aware P & free-aware D routing: PASS")


def test_in_flight_accounting_and_max_tokens_1():
    c = Conductor(num_prefills=1, num_decodes=1, block_size=256, enable_flow_control=True)
    c.on_status(("D_INIT", 0, 100, 100))
    sp_normal = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    sp_one = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    c.enqueue(10, [1] * 512, sp_normal, 2.0)  # est_blocks = 3
    c.enqueue(11, [1] * 256, sp_one, 2.1)     # est_blocks = 2
    c.try_dispatch(2.1)
    assert c.decodes[0].in_flight_reserved == 5
    assert c.decodes[0].effective_free == 95

    # Req 11 在 P 就结束了 (is_finished=True) -> 立刻核销 2 块，不泄漏！
    c.on_status(("P_DONE", 0, 11, 256, True))
    assert c.decodes[0].in_flight_reserved == 3
    assert 11 not in c.in_flight_map

    # Req 10 正常到 D 分配了 2 真实块 -> free=98，同时核销 3 块预留 -> effective_free=98！
    c.on_status(("P_DONE", 0, 10, 512, False))
    assert c.decodes[0].in_flight_reserved == 3
    c.on_status(("D_ALLOC", 0, 10, 98, 1, 2.0, 2.01, 2.05, 2.06, 2.07))
    c.on_status(("D_START", 0, 10, 2.08))
    assert c.decodes[0].in_flight_reserved == 0
    assert c.decodes[0].effective_free == 98
    assert c.traces[10].d_start_ts == 2.08
    print("[Case 3] in_flight_reserved exact release & max_tokens=1: PASS")


def test_watermark_backpressure_and_wakeup():
    c = Conductor(num_prefills=1, num_decodes=1, block_size=256, enable_flow_control=True, watermark_ratio=0.15)
    c.on_status(("D_INIT", 0, 100, 20))  # watermark = 15, 当前 free=20
    c.on_status(("D_STEP", 0, 20, 4, 25.0))  # running=4 (非空卡)
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    # Req 0 需 4 块 (768/256 + 1): 20 - 4 = 16 >= 15 -> 放行!
    c.enqueue(0, [1] * 768, sp, 3.0)
    # Req 1 需 3 块 (512/256 + 1): 16 - 3 = 13 < 15 -> 必须拦截反压!
    c.enqueue(1, [1] * 512, sp, 3.1)
    out = c.try_dispatch(3.1)
    assert len(out) == 1 and out[0][1][0] == 0
    assert c.has_pending() and c.throttled_events >= 1

    # D 结束老请求腾出显存到 25 块 (减去在途 4 块 = 21; 21 - 3 = 18 >= 15) -> 自动唤醒 Req 1!
    c.on_status(("D_STEP", 0, 25, 2, 24.0))
    out2 = c.try_dispatch(3.2)
    assert len(out2) == 1 and out2[0][1][0] == 1 and not c.has_pending()
    print("[Case 4] Watermark backpressure & automatic wakeup: PASS")


def test_tbt_protection_and_empty_card_antideadlock():
    c = Conductor(num_prefills=1, num_decodes=1, block_size=256, enable_flow_control=True, tpot_slo_ms=38.0)
    c.on_status(("D_INIT", 0, 100, 80))
    # D 正在跑且步耗时超 0.95 * 38 = 36.1ms -> 触发 TBT 软反压
    c.on_status(("D_STEP", 0, 80, 5, 37.5))
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    c.enqueue(0, [1] * 256, sp, 4.0)
    assert c.try_dispatch(4.0) == []

    # 所有老请求跑完 (running=0, in_flight=0)，但历史 ewma 仍 > 36.1ms -> 空卡保活必须放行，绝不死锁!
    c.on_status(("D_STEP", 0, 100, 0, 37.0))
    out = c.try_dispatch(4.1)
    assert len(out) == 1 and out[0][1][0] == 0
    print("[Case 5] TBT protection & empty-card anti-deadlock: PASS")


def test_warmup_safety_and_flow_control_off():
    c = Conductor(num_prefills=1, num_decodes=2, block_size=256, enable_flow_control=False)
    c.on_status(("D_INIT", 0, 100, 5))
    c.on_status(("D_INIT", 1, 100, 5))
    # Warmup req_id = -1 绝不能触发 KeyError 或负数
    c.on_status(("P_DONE", 0, -1, 32, False))
    c.on_status(("D_ALLOC", 0, -1, 5, 0, 0.0, 0.0, 0.0, 0.0, 0.0))
    c.on_status(("D_START", 0, -1, 1.0))
    assert c.prefills[0].pending_tokens == 0 and c.decodes[0].in_flight_reserved == 0

    # 关流控时即便只剩 5 块也直接轮询放行，且 throttled_events == 0
    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    c.enqueue(0, [1] * 1024, sp, 5.0)
    c.enqueue(1, [1] * 1024, sp, 5.1)
    out = c.try_dispatch(5.1)
    assert len(out) == 2 and [x[1][3] for x in out] == [0, 1] and c.throttled_events == 0
    print("[Case 6] Warmup safety & flow-control-off ablation: PASS")


if __name__ == "__main__":
    test_init_and_unready_guard()
    test_load_balancing_2p2d()
    test_in_flight_accounting_and_max_tokens_1()
    test_watermark_backpressure_and_wakeup()
    test_tbt_protection_and_empty_card_antideadlock()
    test_warmup_safety_and_flow_control_off()
    print("\nALL ROUTER TESTS PASSED!")