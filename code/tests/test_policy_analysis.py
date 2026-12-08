"""정책 계층: 닫힌 식 확인. design/c3_boundary.md v2 5절 시험값과 6절 수치 예(config 기본값,
T4 A = 0.15 s, pull.lead = rtt_radio)를 대조한다. V는 사용자 결정대로 최악값 T(1 + j)를 쓴다."""
import math

import numpy as np
import pytest

from ldm.layers import Layer
from policy import analysis

DB, C, J = 0.0132, 100.0, 0.1
H, W = 41.0, 60.0                       # 6절 공통(D = 40 s ASSUMED + delta 1 s), 창 60 s
TAU4, TAU3, TAU2 = 0.00596, 0.00532, 0.0082
T4L = Layer("T4", 0.1, 6000, 0.15, "periodic_jitter")
T3L = Layer("T3", 1.0, 2000, 3.0, "periodic_jitter")


def cst(L, A=None, tau=None):
    tau = {"T4": TAU4, "T3": TAU3}[L.name] if tau is None else tau
    return analysis.layer_consts(L.rate, L.period_s, J, L.publish == "poisson", L.a_max if A is None else A, DB, tau)


# ---------------------------------------------------------------- 정리 1(5.2절 단위 시험값)
def test_renewal_values():
    m, d = analysis.renewal(0.1, J, 0.15 - DB - TAU4)
    assert abs(m - 0.1000) < 1e-4 and abs(d[1] - 1.0) < 1e-9
    m, d = analysis.renewal(1.0, J, 3.0 - DB - TAU3)
    assert abs(m - 2.4175) < 2e-3 and abs(d[3] - 0.431) < 3e-3
    m, d = analysis.renewal(1.0, J, 2.0 - DB - TAU3)
    assert abs(m - 1.395) < 3e-3 and abs(d[2] - 0.412) < 3e-3
    m2, _ = analysis.renewal(600.0, 0.0, 1800.0 - DB - TAU2, True, 1 / 600)
    assert abs(m2 - 1349.4) / 1349.4 < 5e-3


@pytest.mark.parametrize("A,c0", [(0.15, 0.13084), (3.0, 2.98148), (2.0, 1.98148)])
def test_renewal_monte_carlo(A, c0):
    T = 0.1 if A < 1 else 1.0
    tau = TAU4 if A < 1 else TAU3
    assert abs(A - DB - tau - c0) < 1e-5
    rng = np.random.default_rng(7)
    G = T * (1 + rng.uniform(-J, J, (200000, int(c0 / (T * (1 - J))) + 2)))
    S = np.cumsum(G, 1)
    N = (S <= c0).sum(1)
    mc = S[np.arange(len(S)), N - 1].mean()
    m, _ = analysis.renewal(T, J, c0)
    assert abs(m - mc) / mc < 5e-3


def test_layer_consts():
    c4 = cst(T4L)
    assert c4["feasible"] and abs(c4["c0"] - 0.13084) < 1e-5 and abs(c4["q_tr"] - 0.0331) < 3e-4
    # late.basis = a_max, prefetch.valid = worst_or_quantile: V = A - d_b - tau_r - T(1 + j)
    assert abs(c4["V"] - (0.15 - DB - TAU4 - 0.11)) < 1e-12 and abs(c4["V"] - 0.02084) < 1e-9
    c3 = cst(T3L)
    assert c3["q_tr"] == 0.0 and abs(c3["V"] - (3.0 - DB - TAU3 - 1.1)) < 1e-12
    # T2(포아송): q_tr = e^{-nu u0} ~ 0.050(critic v2 m-c), V = A - d_b - tau_r - ln(2/eps)/nu(나이 1 - eps/2 분위수)
    for eps, V in ((0.01, 1800 - DB - TAU2 - 600 * math.log(200)), (0.1, 1800 - DB - TAU2 - 600 * math.log(20))):
        t2 = analysis.layer_consts(1 / 600, 600, J, True, 1800, DB, TAU2, eps)
        assert abs(t2["V"] - V) < 1e-9 and abs(t2["q_tr"] - 0.0498) < 5e-4
    assert not cst(T4L, A=0.12)["feasible"]                                              # 6.4절 A/T 1.2


def test_lambert_values():
    assert abs(analysis._solve_x(2.0) - 1.2564) < 1e-4
    assert abs(analysis._solve_x(2.924) - 1.864) < 2e-3


# ---------------------------------------------------------------- 정리 2(6.2절)
@pytest.mark.parametrize("L,K,kappa,lam_star", [
    (2.0, 119898, 2.924, 0.0455), (1.308, 78378, 1.912, 0.0288),
    (2.353, 141060, 3.441, 0.0515), (3.117, 186894, 4.558, 0.0616)])
def test_t4_closed_boundary_table(L, K, kappa, lam_star):
    c4 = cst(T4L)
    D, Kc = analysis.cost_coeffs(10, 6000, C, c4["m"], L, 0.0, c4["q_tr"])
    assert abs(D - 1000.0) < 1e-6                     # n = 1 영역: Delta = nu c
    assert abs(Kc - K) < 25 and abs(Kc / (D * H) - kappa) < 2e-3
    assert abs((6000 / 100) * (L / H) - kappa) < 6e-3  # kappa ~ (S/c)(L/H)
    lam_s, side = analysis.lambda_star(D, Kc, H)
    assert side == "above" and abs(lam_s - lam_star) < 3e-4


def test_lambda_eps_and_kappa_eps():
    for eps, le, ke in ((0.1, 0.0562, 3.91), (0.01, 0.1123, 21.5), (0.001, 0.1685, 145)):
        assert abs(analysis.lambda_eps(eps, H) - le) < 2e-4
        kappa_eps = (1 / eps - 1) / math.log(1 / eps)
        assert abs(kappa_eps - ke) / ke < 3e-3
        # pull 영역이 비지 않을 조건 x*(kappa) >= ln(1/eps) <=> kappa >= kappa_eps
        assert analysis._solve_x(kappa_eps * 1.01) >= math.log(1 / eps)
        assert analysis._solve_x(kappa_eps * 0.99) < math.log(1 / eps)


# ---------------------------------------------------------------- 6.3절 정확식 바이트와 최종 판정
@pytest.mark.parametrize("lam,t4push,t4pull,t3push,t3pull", [
    (0.01, 1.2606e6, 1.2336e6, 42.80e3, 18.37e3), (0.05, 3.1828e6, 3.1913e6, 106.79e3, 46.22e3),
    (0.1, 3.5517e6, 3.6000e6, 118.55e3, 51.47e3), (0.2, 3.5994e6, 3.6590e6, 119.98e3, 52.11e3),
    (1.0, 3.6000e6, 3.6600e6, 120.00e3, 52.12e3)])
def test_exact_bytes_table(lam, t4push, t4pull, t3push, t3pull):
    c4, c3 = cst(T4L), cst(T3L)
    bp, bl = (W * x for x in analysis.bytes_exact(10, 6000, C, lam, H, 2.0, c4["m"], 0.0, c4["q_tr"]))
    assert abs(bp - t4push) / t4push < 1e-3 and abs(bl - t4pull) / t4pull < 1e-3
    bp, bl = (W * x for x in analysis.bytes_exact(1, 2000, C, lam, H, 2.0, c3["m"], 0.0, c3["q_tr"]))
    assert abs(bp - t3push) / t3push < 2e-3 and abs(bl - t3pull) / t3pull < 2e-3


@pytest.mark.parametrize("lam", [0.01, 0.05, 0.1, 0.2, 1.0])
@pytest.mark.parametrize("eps", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1])
def test_t4_always_push_by_default(lam, eps):
    # 6.2절 결론: T4는 lam <= lam*에서 eps 제약, lam > lam*에서 바이트 때문에 push(prefetch 없음)
    mode, why = analysis.decide_mode(10, 6000, C, cst(T4L), lam, eps, H, 2.0, 0.0, 1.0)
    assert mode == "push" and why == ("eps" if lam < analysis.lambda_eps(eps, H) else "bytes")


@pytest.mark.parametrize("lam,eps,mode", [
    (0.01, 0.1, "push"), (0.05, 0.1, "push"), (0.1, 0.1, "pull"), (0.1, 0.01, "push"), (0.1, 0.001, "push"),
    (0.2, 0.001, "pull"), (1.0, 0.001, "pull")])
def test_t3_final_table(lam, eps, mode):
    # 6.3절 T3 최종 열: 바이트로는 늘 pull, prefetch 없음(W >= V) -> lam < lam_eps 이면 push
    assert analysis.decide_mode(1, 2000, C, cst(T3L), lam, eps, H, 2.0, 0.0, 1.0)[0] == mode


def test_eps_constraint_can_be_turned_off():
    assert analysis.decide_mode(1, 2000, C, cst(T3L), 0.01, 0.001, H, 2.0, 0.0, 1.0, eps_constraint=False) \
        == ("pull", "bytes")


def test_prefetch_plan():
    q = lambda level: 10.0 * (level - 0.5)            # 균등 [-5, 5] 오차
    pf, s, p_x, p_miss = analysis.prefetch_plan(q, 0.1, 9.0, 100.0, DB)
    assert pf and abs(s - (100 + q(0.05) - 2 * DB)) < 1e-12 and p_x == 0.05 and p_miss == 0.1
    assert analysis.prefetch_plan(q, 0.1, 8.0, 100.0, DB)[0] is False      # W = 9 > V = 8


def test_num_threshold_and_phase_grid():
    # A/T 축: n = 1 띠(1.5)는 바이트 경계가 lam에 따라 바뀌고, n >= 2(3)는 바이트로 늘 pull
    lam_grid = np.array([0.005, 0.02, 0.05, 0.2, 1.0])
    out = analysis.phase_grid(T4L, [1.2, 1.5, 3.0], lam_grid, [0.1, 0.01], H, lambda e: 2.0,
                              lambda e: 100.0, DB, TAU4, C, J)
    assert out["label_exact"][0].all() and (out["reason"][0] == 2).all()        # 1.2: 실현 불가 -> push
    assert out["label_exact"][1].all()                                          # 1.5: 전부 push(Q1)
    lam_e = analysis.lambda_eps(0.1, H)
    assert (out["label_exact"][2, 0] == (lam_grid < lam_e)).all()                # 3: lam_eps 아래만 push
    assert abs(out["line_star"][1, 0] - 0.0455) < 5e-4
    assert abs(out["m"][2] - analysis.renewal(0.1, J, 0.3 - DB - TAU4)[0]) < 1e-12
    # 바이트만 보면 n = 1 띠에서 lam이 lam* 양쪽으로 바뀐다(정확식과 닫힌 식 모두)
    c15 = cst(T4L, A=0.15)
    D, K = analysis.cost_coeffs(10, 6000, C, c15["m"], 2.0, 0.0, c15["q_tr"])
    lam_s = analysis.lambda_star(D, K, H)[0]
    for lam, want in ((0.5 * lam_s, "pull"), (2.0 * lam_s, "push")):
        assert analysis.decide_mode(10, 6000, C, c15, lam, 0.1, H, 2.0, 0.0, 1.0, eps_constraint=False)[0] == want
        assert analysis.closed_says_push(D, K, H, lam) == (want == "push")


def test_load_window_matches_stationary():
    lam, Hb, dt = 0.05, 41.0, 0.5
    u = np.arange(0, 2000, dt)
    rho_w, r0_w = analysis.load_window(np.full(len(u), lam), (u < Hb).astype(float), dt)
    rho, r0, _ = analysis.load(lam, Hb)
    assert abs(rho_w - rho) < 0.02 and abs(r0_w - r0) < 0.002


def test_start_time_push():
    q = lambda level: 10.0 * (level - 0.5)
    assert abs(analysis.start_time_push(100.0, q, 0.01, DB) - (100 + q(0.01) - 2 * DB)) < 1e-12


def test_statbound_fstar_root_and_limits():
    for G in (1e-3, 0.1, 1.0, 10.0, 1e3):
        F = analysis.statbound_fstar(G)
        assert 1.0 < F < 2.0
        assert abs(F ** 3 - 4 * (1 + G) * F ** 2 + 4 * (1 + 2 * G) * F - 4 * G) < 1e-9
    assert analysis.statbound_fstar(1e-6) > 1.99
    assert analysis.statbound_fstar(1e6) < 1.01


def test_rea_ps_satisfies_constraint():
    lams = np.array([0.5, 0.2, 0.05, 0.0])
    d_up, d_dl, A = 0.0132, 0.006, 2.0
    p = analysis.rea_ps(lams, A, d_up, d_dl)
    act = lams > 0
    assert np.all((p > 0) & (p <= 1))
    lhs = np.sum(lams[act] * p[act] * d_up + 1.0 / p[act])
    rhs = act.sum() + lams[act].sum() * (A - d_dl)
    assert abs(lhs - rhs) < 1e-9 or np.all(p[act] == 1.0)
    assert np.all(analysis.rea_ps(lams, 10 * A, d_up, d_dl)[act] <= p[act] + 1e-12)
    assert np.all(analysis.rea_ps(lams, math.inf, d_up, d_dl) == 0.0)


def test_rsuc_period():
    assert abs(analysis.rsuc_period(0.3, 0.02) - (0.28 / 2)) < 1e-12
    assert math.isinf(analysis.rsuc_period(math.inf, 0.02))
    assert math.isnan(analysis.rsuc_period(0.01, 0.02))


def test_critic_v2_coder_checks():
    # critic v2: 정확식 lam* = 0.0437(닫힌 식 0.0455보다 작음), T4 A/T = 2: m = 0.10008, Delta = 951, kappa = 3.08, lam* = 0.0474
    c4 = cst(T4L)
    ex = analysis.lambda_star_exact(10, 6000, C, H, 2.0, c4["m"], 0.0, c4["q_tr"])
    assert len(ex) == 1 and abs(ex[0] - 0.0437) < 2e-4
    (cl, _), _, _ = analysis.lambda_star_closed(10, 6000, C, c4["m"], 2.0, 0.0, c4["q_tr"], H)
    assert cl > ex[0] and abs(cl - 0.0455) < 3e-4
    c2 = cst(T4L, A=0.2)
    D, K = analysis.cost_coeffs(10, 6000, C, c2["m"], 2.0, 0.0, c2["q_tr"])
    assert abs(c2["m"] - 0.10008) < 2e-5 and abs(D - 951) < 2 and abs(K / (D * H) - 3.08) < 0.01
    assert abs(analysis.lambda_star(D, K, H)[0] - 0.0474) < 3e-4


def test_pull_start_cost_expiry_probability():
    # build_report v3-Q1: T2는 유휴 뒤에도 사본이 유효해 시작 비용이 작다 -> 저밀도에서도 바이트로 pull
    t2 = analysis.layer_consts(1 / 600, 600, J, True, 1800, DB, TAU2, 0.1)
    assert analysis.p_expired(1 / 60, t2["m"]) < 0.05
    assert abs(analysis.p_expired(1 / 60, 0.1) - 1.0) < 1e-3              # T4는 거의 늘 만료
    for lam in (1 / 600, 1 / 60, 0.1, 1.0):
        bp, bl = analysis.bytes_exact(1 / 600, 20000, C, lam, 62.6, 65.3, t2["m"], 0.05, t2["q_tr"])
        assert bl < bp


def test_phase_grid2_axes():
    lam_grid = np.logspace(-3, 0.5, 30)
    out = analysis.phase_grid2(T4L, [1.5, 3.0], [0.001, 0.05, 1.0], [0.1, 0.01], lam_grid, H, DB, TAU4, C, J)
    assert out["label"].shape == (2, 3, 2, 30)
    # n = 1 띠(1.5): sigma/H 작으면 pull 영역 없음, 크면 생김(critic v2 N-3: sigma >= ~0.05 H at eps 0.1)
    assert out["pull_exists"][0, 0, 0] == 0 and out["pull_exists"][0, 2, 0] == 1
    assert abs(out["kappa_eps"][0] - 3.909) < 1e-3
    assert out["pull_exists"][1].all()                                     # n >= 2: 높은 lam에서 pull

# ---------------------------------------------------------------- c3_boundary v3
def test_v3_region_s_t2_and_late():
    # 정리 2 영역 S: d2.5(H 62.6), lam = 1/60 -> B_pull ~ 15.4 B/s, pi_S ~ 0.0438, push <= 69.3 B/s
    t2 = analysis.layer_consts(1 / 600, 600, J, True, 1800, DB, TAU2, 0.01)
    lam, Hh = 1 / 60, 62.6
    bp, bl = analysis.bytes_exact(1 / 600, 20000, C, lam, Hh, 65.3, t2["m"], 0.0, t2["q_tr"])
    assert abs(bl - 15.4) < 0.1 and bp < 69.4 and bl < bp
    pi = analysis.pi_restart(lam, t2["m"], Hh)
    assert abs(pi - 0.0438) < 5e-4
    # 정리 3: 늦음 = e^{-lam H} pi = 0.0154 -> eps 0.01이면 push, 0.02이면 pull
    assert abs(analysis.late_pull(lam, Hh, pi, 1.0) - 0.0154) < 2e-4
    assert analysis.decide_mode(1 / 600, 20000, C, t2, lam, 0.01, Hh, 65.3, 0.0, 1.0)[0] == "push"
    assert analysis.decide_mode(1 / 600, 20000, C, t2, lam, 0.02, Hh, 65.3, 0.0, 1.0)[0] == "pull"


def test_v3_theorem4_xstar_and_r_eps():
    # d2.5 eps 0.01(r = 65.3/62.6, eta = 626): x_L = 5.917, x_inf = 4.111, 정확 근 4.104
    xs = analysis.x_star_exact(60, 65.3 / 62.6, 626, 0.0332)
    mn, xL, xi = analysis.x_star_closed(60, 65.3 / 62.6, 626, 0.0332)
    assert abs(xs - 4.104) < 0.02 and abs(xL - 5.917) < 0.02   # 손 계산 4.104, 스크립트 4.118 and abs(xi - 4.111) < 1e-3 and mn == xi
    # L = 2, H = 41: x_L = 1.864, 정확 근 1.79
    assert abs(analysis.x_star_exact(60, 2 / 41, 410, 0.0332) - 1.79) < 0.01
    # r_eps(eta -> inf): eps 0.1, 0.05, 0.02 -> 0.0706, 0.127, 0.434, eps <= 0.01 -> 없음. eta 626, eps 0.1 -> 0.0709
    for eps, want in ((0.1, 0.0706), (0.05, 0.127), (0.02, 0.434)):
        assert abs(analysis.r_eps(eps, 60, 1e12, 0.0) - want) < 2e-3
    assert analysis.r_eps(0.01, 60, 1e12, 0.0) is None and analysis.r_eps(0.001, 60, 1e12, 0.0) is None
    assert abs(analysis.r_eps(0.1, 60, 626, 0.0332) - 0.0709) < 2e-3


def test_v3_t2_prefetch_split():
    q = lambda level: 10.0 * (level - 0.5)
    pf, s, p_x, p_miss = analysis.prefetch_plan(q, 0.1, 9.6, 100.0, DB, split=4.0)
    assert pf and abs(s - (100 + q(0.025) - 2 * DB)) < 1e-12 and p_x == 0.025 and p_miss == 0.1


def test_phase_grid_r():
    lam_grid = np.logspace(-3, 0.5, 25)
    out = analysis.phase_grid_r(T4L, [1.2, 1.5, 3.0], [0.01, 0.2, 2.0], [0.1, 0.01], lam_grid, 50.0,
                                lambda e, sp: 1e9, 1.0, lambda e: 1.0, DB, TAU4, C, J)
    assert out["label"].shape == (3, 3, 2, 25)
    assert out["pull_exists"][0].sum() == 0                     # 1.2: 실현 불가
    assert out["pull_exists"][1, 0, 0] == 0 and out["pull_exists"][1, 2, 0] == 1   # 1.5: r 작으면 없음, 크면 있음
    assert out["pull_exists"][1, :, 1].sum() == 0               # eps 0.01 < eps_min: n = 1 띠에 pull 영역 없음
    assert abs(out["r_eps"][0] - analysis.r_eps(0.1, 60, 10 * 50.0, out_q := analysis.layer_consts(
        10, 0.1, J, False, 0.15, DB, TAU4, 0.1)["q_tr"])) < 1e-12 and out_q > 0