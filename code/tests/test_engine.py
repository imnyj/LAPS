"""망, 엔진 계층: 손 계산 가능한 합성 사례, (c) 순서 관계, (d) 같은 seed 같은 결과.

합성 사례는 T4 한도 0.3 s, T3 3 s(cfg0, 주기의 3배)를 쓴다.
"""
import copy

import numpy as np
import pytest

from conftest import REAL_ENV, REAL_EVAL_SEED, fake_stats, real_files_or_skip, synthetic_ze, zero_predictor
from engine import Engine
from policy.baselines import EarlySub, Oracle, PullOnly
from run import simulate


def _cfg(cfg0, **kw):
    c = copy.deepcopy(cfg0)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _run(cfg0, layers, cls, ze=None, seed=3):
    ze = ze or synthetic_ze()
    pred = zero_predictor()
    pol = cls(cfg0, layers, predictor=pred, rng=np.random.default_rng(0))
    eng = Engine(cfg0, layers, ze, pol, pred, seed, stats=fake_stats())
    return eng, eng.run()


def test_pullonly_first_receive_once(cfg0, layers3):
    c = _cfg(cfg0, pull_refresh="once")
    eng, out = _run(c, layers3, PullOnly)
    db = c.backhaul["delay_s"]
    for li in range(4):
        # 진입 100 s, 사본 없음 -> pull 왕복 2 d_b + 무선 지연
        assert abs(eng.tf[0, li] - (100.0 + 2 * db + eng.radio[li])) < 1e-9
    assert out["sig_PullReq"] == 4
    assert out["bh_msgs_T4"] == 1 and out["bh_bytes_T1"] == layers3[0].size_bytes


def test_expiry_refresh_without_lead(cfg0, layers3):
    once = _run(_cfg(cfg0, pull_refresh="once"), layers3, PullOnly)[1]
    eng, exp = _run(_cfg(cfg0, pull_lead="none"), layers3, PullOnly)
    db = cfg0.backhaul["delay_s"]
    assert abs(eng.tf[0, 3] - (100.0 + 2 * db + eng.radio[3])) < 1e-9
    # 만료 재요청으로 T4, T3 위반이 크게 준다. 남는 위반은 만료 뒤 새 판이 오기까지(2 d_b + 무선)
    assert exp["viol_T4"] < 0.5 * once["viol_T4"] and exp["viol_T3"] < 0.2 * once["viol_T3"]
    assert exp["sig_PullReq"] >= 60 / 0.3
    assert 0.05 < exp["viol_T4"] < 0.2          # c3_boundary 1.3절 v_pull = 0.123 근처


def test_pull_lead_removes_violation(cfg0, layers3):
    # pull.lead = rtt: 만료 문턱 A - (2 d_b + tau_r)에 요청 -> 새 판이 한도 전에 닿는다
    _, no = _run(_cfg(cfg0, pull_lead="none"), layers3, PullOnly)
    eng, lead = _run(cfg0, layers3, PullOnly)
    first = (2 * cfg0.backhaul["delay_s"] + eng.radio[3]) / 60.0       # 첫 수신 전(판 없음)만 남는다
    assert lead["viol_T4"] < first + 1e-3 and lead["viol_T3"] < 1e-3
    assert lead["viol_T4"] < 0.1 * no["viol_T4"]
    assert lead["bh_bytes_T4"] > no["bh_bytes_T4"]                     # 대신 갱신이 조금 잦다


def test_t2_pull_hold(cfg0, layers3):
    # T2(포아송): 만료 때 새 판이 없으면 서버에 걸어 두고 새 판이 생기면 바로 받는다 -> aos 위반 0 근처
    ze = synthetic_ze(n_steps=8000, visits=((100.0, 7900.0),))
    c = _cfg(cfg0, sim_s=8000.0)
    eng, out = _run(c, layers3, PullOnly, ze)
    assert out["viol_T2"] < 1e-3
    pubs = eng.publisher.times(0, 0, 1)
    n_new = ((pubs > 100) & (pubs < 7900)).sum()
    assert out["bh_msgs_T2"] <= n_new + 1          # 새 판마다 많아야 1회


def test_leave_detect_and_oracle(cfg0, layers3):
    eng, out = _run(cfg0, layers3, Oracle)
    for li in range(4):
        assert abs(eng.tf[0, li] - (100.0 + eng.radio[li])) < 1e-9
    assert abs(out["viol_T4"] - eng.radio[3] / 60.0) < 1e-9
    db, det = cfg0.backhaul["delay_s"], cfg0.leave_detect_s
    pubs = eng.publisher.times(0, 0, 3)
    n = ((pubs >= 100 - db - 1e-6) & (pubs < 160 + det + db)).sum()
    assert out["bh_msgs_T4"] in (n, n + 1)
    assert out["sig_Subscribe"] == 4 and out["sig_Unsubscribe"] == 4


def test_earlysub_subscribes_from_route(cfg0, layers3):
    eng, out = _run(cfg0, layers3, EarlySub)
    db, det = cfg0.backhaul["delay_s"], cfg0.leave_detect_s
    pubs = eng.publisher.times(0, 0, 3)
    n = ((pubs >= db) & (pubs < 160 + det + db)).sum()
    assert out["bh_msgs_T4"] in (n, n + 1)
    assert out["sig_RouteReport"] == 1


def test_topic_units(cfg0, layers3):
    c = _cfg(cfg0, pull_refresh="once")
    eng, out = _run(c, layers3, PullOnly, synthetic_ze(edges=(0, 1)))
    assert out["n_demands"] == 2 and out["sig_PullReq"] == 8          # 구간 토픽 2개 x 4계층
    assert abs(out["dwell_s"] - 120.0) < 1e-9
    eng, out = _run(_cfg(c, topic_unit="zone"), layers3, PullOnly, synthetic_ze(edges=(0, 1)))
    assert out["n_demands"] == 1 and out["sig_PullReq"] == 4


def _proposed(eps=0.01):
    from policy.proposed import LayeredProxySub
    return lambda c, L, predictor, rng: LayeredProxySub(c, L, eps=eps, predictor=predictor, rng=rng)


def test_proposed_modes_follow_boundary(cfg0, layers3, cfg):
    # 한도 = 3 x 주기: T4, T3 모두 nu*m > 1 + c/S -> pull(c3_boundary 4.3절). 오차 0이면 첫 수신 = 도착 + 무선
    eng, out = _run(cfg0, layers3, _proposed())
    assert out["push_frac_T4"] == 0.0 and out["push_frac_T3"] == 0.0
    # T2: eps 0.01이면 V = 1800 - ... - 600 ln(100) < 0이라 prefetch 없음 -> 저도착률에서 첫 수신 제약으로 push
    assert out["push_frac_T2"] == 1.0 and out["sig_Subscribe"] == 1
    for li in range(4):
        assert abs(eng.tf[0, li] - (100.0 + eng.radio[li])) < 1e-9     # prefetch가 도착에 맞음
    assert out["viol_T4"] < 1e-3 and out["viol_T3"] < 1e-3
    # 한도 = 1.2 x 주기: T3 pull 실현 가능하지만 nu*m < 1 + c/S -> 점유가 길면 push
    c12 = cfg.with_amax_ratio(1.2)
    c12.warmup_s = 0.0
    from ldm.layers import layers_from
    L12 = layers_from(c12)
    eng, out = _run(c12, L12, _proposed())
    assert out["push_frac_T4"] == 1.0                                   # T4: pull 실현 불가
    assert out["push_frac_T3"] == 1.0
    # T3 push 실현 가능(1.1 + d_b + tau_r <= 1.2) -> 위반 0 근처. T4는 push도 실현 불가(0.11 + 0.019 > 0.12)
    assert out["viol_T3"] < 1e-3 and 0.0 < out["viol_T4"] < 0.1


def test_shared_copy_reuse(cfg0, layers3):
    ze = synthetic_ze(visits=((100.0, 160.0), (100.001, 150.0)))
    eng, out = _run(_cfg(cfg0, pull_refresh="once"), layers3, PullOnly, ze)
    assert out["sig_PullReq"] == 4
    assert abs(eng.tf[1, 0] - eng.tf[0, 0]) < 1e-9


@pytest.fixture(scope="module")
def real_runs():
    from config import load_config
    cfg = load_config()
    real_files_or_skip(cfg)
    return {m: simulate(cfg, REAL_ENV, REAL_EVAL_SEED, m) for m in ("Oracle", "PullOnly", "EarlySub")}


def test_order_oracle(real_runs):
    o, p, e = real_runs["Oracle"], real_runs["PullOnly"], real_runs["EarlySub"]
    # (c) Oracle: aos 정의로 T2~T4 위반 거의 0, 백홀 Oracle < EarlySub
    assert o["viol_T4"] < 1e-3 and o["viol_T3"] < 1e-3 and o["viol_T2"] < 1e-3
    assert o["bh_bytes"] < e["bh_bytes"]
    assert o["viol_all"] <= p["viol_all"] + 1e-3


def test_same_seed_same_result(cfg):
    real_files_or_skip(cfg)
    drop = ("wall_s", "rss_MB", "peak_MB")
    a = simulate(cfg, REAL_ENV, REAL_EVAL_SEED, "ReA", knob=1.0)
    b = simulate(cfg, REAL_ENV, REAL_EVAL_SEED, "ReA", knob=1.0)
    assert {k: v for k, v in a.items() if k not in drop} == {k: v for k, v in b.items() if k not in drop}
    c = simulate(cfg, REAL_ENV, REAL_EVAL_SEED, "Proposed", eps=0.01)
    d = simulate(cfg, REAL_ENV, REAL_EVAL_SEED, "Proposed", eps=0.01)
    assert {k: v for k, v in c.items() if k not in drop} == {k: v for k, v in d.items() if k not in drop}


def test_measured_pull_interval_matches_renewal(cfg0, layers3):
    # critic C-1: 점유가 이어지는 토픽에서 측정한 만료 pull 간격 평균 = 재생식 m
    from policy import analysis
    ze = synthetic_ze(n_steps=4000, visits=((100.0, 3900.0),))
    c = _cfg(cfg0, sim_s=4000.0)
    eng, out = _run(c, layers3, PullOnly, ze)
    for li, name in ((3, "T4"), (2, "T3")):
        L = layers3[li]
        m = analysis.layer_consts(L.rate, L.period_s, c.jitter_frac, False, L.a_max, c.backhaul["delay_s"],
                                  eng.radio[li])["m"]
        measured = (3901.0 - 100.0) / out[f"pullreq_{name}"]       # 체류 + 감지 1 s 동안의 요청 간격
        assert abs(measured - m) / m < 0.02, (name, measured, m)

def test_demand_until_edge_exit(cfg0, layers3):
    # 들어오는 구간(역할 0)은 노드 통과(130 s)까지, 나가는 구간은 구역 이탈(160 s)까지 필요
    ze = synthetic_ze(edges=(0, 1), t_node=130.0)
    eng, out = _run(cfg0, layers3, Oracle, ze)
    assert abs(out["dwell_s"] - (30.0 + 60.0)) < 1e-9
    assert list(eng.dem_t_out) == [130.0, 160.0]
    # 들어오는 구간 토픽의 구독은 노드 통과 + 감지 1 s 뒤 해제된다
    db, det = cfg0.backhaul["delay_s"], cfg0.leave_detect_s
    pubs = eng.publisher.times(0, 0, 3)
    n0 = ((pubs >= 100 - db - 1e-6) & (pubs < 130 + det + db)).sum()
    pubs1 = eng.publisher.times(0, 1, 3)
    n1 = ((pubs1 >= 100 - db - 1e-6) & (pubs1 < 160 + det + db)).sum()
    assert out["bh_msgs_T4"] in range(n0 + n1, n0 + n1 + 3)
    c = _cfg(cfg0, demand_until="zone_exit")
    _, out2 = _run(c, layers3, Oracle, synthetic_ze(edges=(0, 1), t_node=130.0))
    assert abs(out2["dwell_s"] - 120.0) < 1e-9


def test_late_basis_a_max(cfg0, layers3):
    # RSUC는 사본을 그대로 준다. 진입 순간 사본 AoI > A_max이면 제때 받아도 늦음으로 센다
    from policy.baselines import RSUC
    eng, out = _run(cfg0, layers3, lambda c, L, predictor, rng: RSUC(c, L, knob=10.0, predictor=predictor, rng=rng))
    assert out["late_T4"] == 1.0          # T4 주기 10배: 진입 때 사본이 한도를 넘음
    eng, out = _run(cfg0, layers3, Oracle)
    assert out["late_T4"] == 0.0

@pytest.mark.parametrize("method,eps,knob", [("PullOnly", None, None), ("ReA", None, 1.0), ("StatBound", None, 1e6),
                                             ("Proposed", 0.01, None)])
def test_fast_chain_same_result(cfg, method, eps, knob):
    # 만료 재요청 사슬 단축(fast_chain)은 결과를 바꾸지 않는다(사건 수만 준다)
    real_files_or_skip(cfg)
    from ldm.layers import layers_from
    from mobility.extract import load_zone_events
    from mobility.predictor import ArrivalPredictor, load_topic_stats
    from run import make_policy, predictor_file, stats_file
    from scenario import Scenario
    L = layers_from(cfg)
    ze = load_zone_events(Scenario(cfg.mobility_root, REAL_ENV, REAL_EVAL_SEED).zone_file)
    P = ArrivalPredictor.load(predictor_file(REAL_ENV))
    st = load_topic_stats(stats_file(REAL_ENV))
    outs = []
    for fast in (False, True):
        eng = Engine(cfg, L, ze, make_policy(method, cfg, L, eps, knob, P, REAL_EVAL_SEED), P, REAL_EVAL_SEED, stats=st)
        eng.fast_chain = fast
        outs.append(eng.run())
    a, b = ({k: v for k, v in o.items() if k != "n_events"} for o in outs)
    assert a == b
    assert outs[1]["n_events"] < outs[0]["n_events"]

def test_c1_longpoll_kept_after_subscribe_notify(cfg0, layers3):
    # critic C-1: T2 장기 대기 pull이 걸린 동안 Subscribe 답(Notify)이 표시를 지우면 안 되고,
    # 그 뒤 진입한 차량은 (서버에 더 새 판이 없으므로) 사본을 바로 받아야 한다
    ze = synthetic_ze(n_steps=8000, visits=((100.0, 7900.0), (1900.0, 1950.0)))
    pred = zero_predictor()
    eng = Engine(_cfg(cfg0, sim_s=8000.0), layers3, ze, PullOnly(cfg0, layers3, predictor=pred,
                                                                  rng=np.random.default_rng(0)), pred, 3,
                 stats=fake_stats())
    rsu, li = eng.rsus[0], 1
    eng.publisher._cache[(0, 0, li)] = np.array([-100.0, 6000.0])
    rsu._pl.clear()
    rsu.pull(0, li, 0.0)                               # 사본 생성 -100
    rsu.present[0][7] = 0
    rsu.pull(0, li, 1750.0, longpoll=True)             # 새 판 없음 -> 6000까지 걸어 둠
    tp = rsu.topics[0, li]
    assert tp.longpoll and tp.pending > 6000
    rsu.subscribe(0, li, 1800.0)                       # Notify 답
    assert tp.longpoll
    rsu.on_vehicle_enter([(1, 0)], 8, 1900.0, ["fresh"] * 4)
    assert abs(eng.tf[1, li] - (1900.0 + eng.radio[li])) < 1e-9
    # 걸어 둔 답은 도착 순서를 지켜 사본 목록에 들어간다(정렬 유지)
    assert tp.pull_t == sorted(tp.pull_t)

def test_pred_update_message(cfg0, layers3):
    # LP1-03: 서빙 RSU가 경로상 남은 RSU마다 PredUpdate 1건(제어 메시지 크기)을 보낸다. 예측을 안 쓰는 방안은 0건
    eng, out = _run(cfg0, layers3, EarlySub)
    assert out["sig_PredUpdate"] == 0
    veh = eng.vehicles[0]
    t = 0.5 * (eng.book.t0 + eng.book.t1)
    before_m, before_b = eng.book.sig_msgs["PredUpdate"], eng.book.sig_bytes["PredUpdate"]
    n_exp = max(veh.j1 - (veh.j0 - 1 + 1), 0)
    n = eng.send_pred_update(veh, t, veh.j0 - 1)
    assert n == n_exp
    assert eng.book.sig_msgs["PredUpdate"] - before_m == n
    assert eng.book.sig_bytes["PredUpdate"] - before_b == n * cfg0.ctrl_B
    assert eng.send_pred_update(veh, t, veh.j1 - 1) == 0
