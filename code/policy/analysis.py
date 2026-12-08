"""L0 policy/analysis.py: 닫힌 식. 정책과 이론 곡선(상 그림)이 같은 식을 쓴다.

C1, C2, C3는 design/c3_boundary.md v2(정리 1~3, 5절 의사코드)를 옮겼다.
- 정리 1: renewal(재생식 m과 n 분포), layer_consts(tau_r, g, c0, 실현, q_tr, V)
- 정리 2: load, bytes_exact(정확식), cost_coeffs, lambda_star(1차 근사 닫힌 식, Lambert W)
- 정리 3: lambda_eps, prefetch_plan, decide_mode(실현 -> 첫 수신 제약 -> 바이트)
- phase_grid: (A/T, lam, eps) 판정 배열과 경계선(정확식 판정과 닫힌 식 경계 둘 다)
- C1: start_quantile, start_time_push
- boundary_time: 계층도(design/code_hierarchy.md)의 이름. decide_mode를 부른다
- 비교 방안: statbound_fstar(Abolhassani 2024 식 13), rea_ps(Zhang 2022 식 44, 45), rsuc_period(식 19 변형)
사용자 결정(2026-11-09): lam*는 1차 근사 닫힌 식과 정확식(창별 바이트 직접 비교)을 함께 둔다. 정책 판정은 정확식이다.
사용자 결정(2026-11-11, config "v3 이후 수정"):
- late.basis = a_max: 늦음 = 진입 순간 AoI <= A인 사본이 없음. prefetch 유효 시간 V = A - d_b - tau_r - U_w.
- prefetch.valid = worst_or_quantile: U_w = T(1 + j)(주기), T2(포아송)는 판 나이의 (1 - eps/2) 분위수 ln(2/eps)/nu,
  T2 미리 받기 시각과 폭은 eps/4(c3_boundary v3 Q2, 사용자 결정 2026-11-11).
- c3_boundary v3 정리 2, 3: 사본 만료 확률 pi를 점유 시작 비용과 첫 수신 늦음에 곱한다. 영역 L(m <= H):
  pi_L = (1 - e^{-lam m})/(lam m)(I ~ m 근사), 영역 S(m > H, T2): pi_S = 1/(lam m + e^{-lam H}),
  B_pull_S = (S + c)(1 + q_tr)/(m + e^{-lam H}/lam). P(늦음 | pull) = p_miss pi e^{-lam H}.
- 상 그림: phase_grid_r(축 = amax_ratio, r = L/H, sigma/H는 보조 배열). 판정은 정확식 decide_mode.
  phase_grid, phase_grid2는 이전 판 축(lam, sigma/H 정규 모형)으로 남긴다.
"""
from statistics import NormalDist

_Z = NormalDist()
import math

import numpy as np


# ---------------------------------------------------------------- 정리 1
def renewal(T, jitter, c0, poisson=False, nu=None, n_grid=2000):
    """m = E[S_{N(c0)}]와 n 분포 {n: P(N(c0) = n)}.

    받은 판의 생성 시각부터 c0 = A - d_b - tau_r 뒤 다음 요청이 서버에 닿으므로 연속 pull 간격은 연속해서
    받은 두 판의 생성 시각 차다. 발행 간격 ~ T(1 + U[-j, j]) 독립 동일 분포(ldm/publisher.py).
    N(c0) = 0이면 다음 판(S_1)을 받는다(포아송은 until_new, 주기는 재질의).
    포아송: m = c0 - (1 - e^{-nu c0})/nu + e^{-nu c0}(c0 + 1/nu). 주기 지터: 격자 합성곱 수치 적분.
    """
    if poisson:
        e = math.exp(-nu * c0)
        return c0 - (1.0 - e) / nu + e * (c0 + 1.0 / nu), {}
    a, b = T * (1.0 - jitter), T * (1.0 + jitter)
    if jitter <= 0:
        n = math.floor(c0 / T)
        return (T * n, {n: 1.0}) if n >= 1 else (T, {0: 1.0})
    if c0 < a:
        return (a + b) / 2.0, {0: 1.0}
    dx = (b - a) / n_grid
    f = np.full(n_grid, 1.0 / (b - a))

    def surv(u):                                          # P(간격 > u)
        return np.clip((b - u) / (b - a), 0.0, 1.0)

    p0 = float(surv(c0)) if c0 < b else 0.0
    m = p0 * (c0 + b) / 2.0 if p0 > 0 else 0.0           # N = 0: E[X; X > c0]
    dist = {0: p0} if p0 > 0 else {}
    dens, off, n = f.copy(), a, 1
    while off <= c0:
        s = off + (np.arange(len(dens)) + 0.5) * dx
        w = dens * dx * surv(c0 - s) * (s <= c0)
        m += float((s * w).sum())
        if w.sum() > 1e-12:
            dist[n] = float(w.sum())
        dens = np.convolve(dens, f) * dx
        off += a
        n += 1
    return m, dist


def renewal_m(T, jitter, c0, poisson=False, nu=None, n_grid=2000):
    return renewal(T, jitter, c0, poisson, nu, n_grid)[0]


def layer_consts(nu, T, jitter, poisson, A, d_b, tau_r, eps=None, g=None):
    """계층 상수(5.2절 layer_consts). pull.lead = rtt_radio: g = 2 d_b + tau_r, c0 = A - d_b - tau_r.

    실현: 주기 발행이면 c0 >= T(1 + j)(= A >= T(1 + j) + d_b + tau_r), 포아송은 늘 참.
    q_tr = P(U_st >= u0), u0 = A - 3 d_b - 2 tau_r(첫 pull 과도, 정리 1 (f)). 주기는 int P(G > u) du / T,
    포아송은 e^{-nu u0}(critic v2 m-c).
    V = A - d_b - tau_r - U_w(late.basis = a_max, prefetch.valid = worst_or_quantile).
    U_w = T(1 + j)(주기), -ln(eps)/nu(포아송, eps 없으면 nan).
    """
    g = 2.0 * d_b + tau_r
    c0 = A - d_b - tau_r
    if nu <= 0:
        return {"tau_r": tau_r, "g": g, "c0": math.inf, "feasible": True, "q_tr": 0.0, "V": math.inf,
                "m": math.inf, "n_dist": {}}
    u0 = A - g - d_b - tau_r                        # rtt_radio이면 A - 3 d_b - 2 tau_r
    if poisson:
        feasible, q_tr = True, math.exp(-nu * max(u0, 0.0))
        worst = math.log(2.0 / eps) / nu if eps else math.nan      # 판 나이의 (1 - eps/2) 분위수
    else:
        a, b = T * (1.0 - jitter), T * (1.0 + jitter)
        feasible = c0 >= b
        if u0 <= a:
            integ = (a - u0) + (b - a) / 2.0
        elif u0 < b:
            integ = (b - u0) ** 2 / (2.0 * (b - a))
        else:
            integ = 0.0
        q_tr = min(1.0, integ / T)
        worst = b
    m, dist = renewal(T, jitter, c0, poisson, nu)
    return {"tau_r": tau_r, "g": g, "c0": c0, "feasible": feasible, "q_tr": q_tr, "V": A - d_b - tau_r - worst,
            "m": m, "n_dist": dist}


# ---------------------------------------------------------------- 정리 2
def load(lam, H):
    """M/G/inf 정상 점유: (rho, r_0, E[B])."""
    x = lam * H
    rho = -math.expm1(-x)
    r0 = lam * math.exp(-x)
    EB = (math.expm1(x) / lam if x < 700 else math.inf) if lam > 0 else H
    return rho, r0, EB


load_stationary = load


def load_window(lam_series, H_surv, dt):
    """창 안 lam(t) 격자와 P(H > u) 격자로 rho, r_0 창 평균(정상 근사 대조용 합성곱식)."""
    lam = np.asarray(lam_series, float)
    S = np.asarray(H_surv, float)
    N = np.convolve(lam, S)[:len(lam)] * dt
    return float((-np.expm1(-N)).mean()), float((lam * np.exp(-N)).mean())


def p_expired(lam, m):
    """pull 점유 구간이 시작될 때 RSU 사본이 만료됐을 확률 (1 - e^{-lam m})/(lam m). m = inf(T1)이면 0."""
    if math.isinf(m):
        return 0.0
    x = lam * m
    if x < 1e-9:
        return 1.0
    return -math.expm1(-x) / x


def pi_restart(lam, m, H):
    """점유 시작 때 RSU 사본이 만료됐을 확률(c3_boundary v3 정리 2). 영역 L(m <= H): (1 - e^{-lam m})/(lam m),
    영역 S(m > H): 1/(lam m + e^{-lam H}). m = inf(T1)이면 0."""
    if math.isinf(m):
        return 0.0
    if lam <= 0:
        return 1.0
    if m <= H:
        return p_expired(lam, m)
    return min(1.0, 1.0 / (lam * m + math.exp(-lam * H)))


def late_pull(lam, H, pi, p_miss):
    """P(첫 수신 늦음 | pull) = p_miss pi e^{-lam H}."""
    return p_miss * pi * math.exp(-lam * H)


def bytes_exact(nu, S, c, lam, H, L, m, p_x, q_tr, pi_new=1.0):
    """정확식(B/s, c3_boundary v3 정리 2). a = e^{-lam H}, b = e^{-lam L}.
    push = nu S (1 - ab) + lam ab (pi_new S + 2c).
    pull 영역 L(m <= H) = ((S + c)/m)(1 - a) + lam a (S + c) pi_L (1 + p_x + q_tr),
    pull 영역 S(m > H) = (S + c)(1 + q_tr)/(m + a/lam)."""
    a, b = math.exp(-lam * H), math.exp(-lam * L)
    b_push = nu * S * (1.0 - a * b) + lam * a * b * (pi_new * S + 2.0 * c)
    if math.isinf(m):
        b_pull = 0.0
    elif m <= H:
        b_pull = (S + c) / m * (1.0 - a) + lam * a * (S + c) * pi_restart(lam, m, H) * (1.0 + p_x + q_tr)
    else:
        b_pull = (S + c) * (1.0 + q_tr) / (m + (a / lam if lam > 0 else math.inf))
    return b_push, b_pull


def cost_coeffs(nu, S, c, m, L, p_x, q_tr=0.0, p_exp=1.0):
    """Delta = (S + c)/m - nu S,  K = nu S L + (S + 2c) - (S + c)(P_exp + p_x + q_tr) (1차 근사).
    P_exp = 1이면 v2의 K = nu S L + c - (S + c)(p_x + q_tr)와 같다."""
    Delta = (0.0 if math.isinf(m) else (S + c) / m) - nu * S
    K = nu * S * L + (S + 2.0 * c) - (S + c) * (p_exp + p_x + q_tr)
    return Delta, K


def _solve_x(kappa):
    """e^x = 1 + kappa x 의 양의 근(kappa > 1). x* = -W_{-1}(-e^{-1/kappa}/kappa) - 1/kappa."""
    f = lambda x: math.expm1(x) - kappa * x
    lo, hi = 1e-12, 1.0
    while f(hi) < 0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def lambda_star(Delta, K, H):
    """닫힌 식 경계: Delta E[B](lam) = K 의 해."""
    if Delta == 0:
        return "always_pull" if K >= 0 else "always_push"
    ratio = K / Delta
    if ratio <= H:
        return "always_push" if Delta > 0 else "always_pull"
    kappa = ratio / H
    if kappa < 1.0 + 1e-9:
        return "always_push" if Delta > 0 else "always_pull"
    return (_solve_x(kappa) / H, "above" if Delta > 0 else "below")


def lambda_star_closed(nu, S, c, m, L, p_x, q_tr, H, iters=20):
    """P_exp가 lam에 의존하므로 lam*를 고정점으로 푼다(P_exp = 1에서 시작). T3, T4는 P_exp ~ 1이라 1회로 끝난다."""
    p_exp = 1.0
    r = None
    for _ in range(iters):
        D, K = cost_coeffs(nu, S, c, m, L, p_x, q_tr, p_exp)
        r = lambda_star(D, K, H)
        if isinstance(r, str):
            return r, D, K
        new = p_expired(r[0], m)
        if abs(new - p_exp) < 1e-9:
            break
        p_exp = new
    return r, D, K


def lambda_star_exact(nu, S, c, H, L, m, p_x, q_tr, lo=1e-6, hi=10.0, n=400):
    """정확식 bytes_exact의 push - pull 부호가 바뀌는 lam(로그 격자에서 찾고 이분법으로 다듬음). 없으면 None."""
    f = lambda lam: (lambda b: b[0] - b[1])(bytes_exact(nu, S, c, lam, H, L, m, p_x, q_tr))
    grid = [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
    vals = [f(x) for x in grid]
    out = []
    for i in range(n - 1):
        if (vals[i] > 0) != (vals[i + 1] > 0):
            a, b = grid[i], grid[i + 1]
            for _ in range(80):
                mid = 0.5 * (a + b)
                if (f(mid) > 0) == (vals[i] > 0):
                    a = mid
                else:
                    b = mid
            out.append(0.5 * (a + b))
    return out or None


def closed_says_push(Delta, K, H, lam):
    r = lambda_star(Delta, K, H)
    if isinstance(r, str):
        return r == "always_push"
    lam_s, side = r
    return (lam > lam_s) == (side == "above")


# ---------------------------------------------------------------- 정리 3
def lambda_eps(eps, H):
    """prefetch 없는 pull이 첫 수신 제약을 지키는 최소 도착률 ln(1/eps)/H."""
    return math.log(1.0 / eps) / H


def prefetch_plan(F_inv, eps, V, t_hat, d_b, split=2.0):
    """(prefetch 여부, s_p, p_x, p_miss). W = F^{-1}(1 - eps/split) - F^{-1}(eps/split) <= V 일 때만 1회.
    split = 2(주기 계층), 4(T2: 시각과 폭을 eps/4로, 판 나이 분위수 eps/2와 합쳐 p_miss <= eps)."""
    q = eps / split
    if not math.isfinite(V):
        return True, t_hat + F_inv(q) - 2.0 * d_b, 0.0, 0.0
    W = F_inv(1.0 - q) - F_inv(q)
    if W <= V:
        return True, t_hat + F_inv(q) - 2.0 * d_b, q, eps
    return False, None, 0.0, 1.0


def decide_mode(nu, S, c, cst, lam, eps, H, L, p_x, p_miss, eps_constraint=True):
    """(모드, 사유). 실현 불가 -> push(infeasible). 첫 수신 제약 p_miss e^{-lam H} > eps -> push(eps).
    그 밖에는 정확식 바이트 비교(bytes). nu = 0이면 pull(nu0)."""
    if nu <= 0:
        return "pull", "nu0"
    if not cst["feasible"]:
        return "push", "infeasible"
    if eps_constraint and late_pull(lam, H, pi_restart(lam, cst["m"], H), p_miss) > eps:
        return "push", "eps"
    bp, bl = bytes_exact(nu, S, c, lam, H, L, cst["m"], p_x, cst["q_tr"])
    return ("push", "bytes") if bp < bl else ("pull", "bytes")


def boundary_time(lam_t, layer, cst, eps, H, L, p_x, p_miss, c, eps_constraint=True):
    """계층도 이름: 시각 t의 예측 도착률 lam_t로 그 토픽 계층의 모드를 정한다(decide_mode)."""
    return decide_mode(layer.rate, layer.size_bytes, c, cst, lam_t, eps, H, L, p_x, p_miss, eps_constraint)


def phase_grid(layer, a_grid, lam_grid, eps_grid, H, L_of_eps, W_of_eps, d_b, tau_r, c, jitter):
    """(A/T, lam, eps) 판정 배열.

    label_exact[a, e, l]: 정책 판정(1 = push), reason 코드(0 bytes, 1 eps, 2 infeasible, 3 nu0).
    label_closed[a, e, l]: 바이트를 1차 근사 닫힌 식으로 본 판정(같은 실현, 제약 규칙).
    line_star[a, e]: 닫힌 식 lam*(없으면 nan, 방향은 star_side +1 above, -1 below, 0 always).
    line_eps[a, e]: lam_eps(prefetch가 되면 0).
    W_of_eps(eps): 예측 오차 폭 F^{-1}(1 - eps/2) - F^{-1}(eps/2).
    """
    poisson = layer.publish == "poisson"
    nA, nE, nL = len(a_grid), len(eps_grid), len(lam_grid)
    lab_x = np.zeros((nA, nE, nL), np.int8)
    lab_c = np.zeros((nA, nE, nL), np.int8)
    why = np.zeros((nA, nE, nL), np.int8)
    line_star = np.full((nA, nE), np.nan)
    star_side = np.zeros((nA, nE), np.int8)
    line_eps = np.full((nA, nE), np.nan)
    m_arr = np.zeros(nA)
    codes = {"bytes": 0, "eps": 1, "infeasible": 2, "nu0": 3}
    for ia, a in enumerate(a_grid):
        for ie, eps in enumerate(eps_grid):
            cst = layer_consts(layer.rate, layer.period_s, jitter, poisson, a * layer.period_s, d_b, tau_r, eps)
            m_arr[ia] = cst["m"]
            pf = W_of_eps(eps) <= cst["V"]
            p_x, p_miss = (eps / 2.0, eps) if pf else (0.0, 1.0)
            L = L_of_eps(eps)
            r, Delta, K = lambda_star_closed(layer.rate, layer.size_bytes, c, cst["m"], L, p_x, cst["q_tr"], H)
            if isinstance(r, tuple):
                line_star[ia, ie], star_side[ia, ie] = r[0], 1 if r[1] == "above" else -1
            line_eps[ia, ie] = 0.0 if pf else lambda_eps(eps, H)
            for il, lam in enumerate(lam_grid):
                mode, reason = decide_mode(layer.rate, layer.size_bytes, c, cst, lam, eps, H, L, p_x, p_miss)
                lab_x[ia, ie, il] = mode == "push"
                why[ia, ie, il] = codes[reason]
                if reason == "bytes":
                    lab_c[ia, ie, il] = closed_says_push(Delta, K, H, lam)
                else:
                    lab_c[ia, ie, il] = mode == "push"
    return {"label_exact": lab_x, "label_closed": lab_c, "reason": why, "line_star": line_star,
            "star_side": star_side, "line_eps": line_eps, "m": m_arr}


def phase_grid2(layer, a_grid, s_grid, eps_grid, lam_grid, H, d_b, tau_r, c, jitter):
    """phase.axes = (amax_ratio, sigma/H): 오차 e ~ N(0, sigma), sigma = s H.

    L(eps) = -sigma z_eps + 2 d_b, W(eps) = 2 sigma z_{1-eps/2}. 출력:
    label[a, s, e, l] (1 = push, 정확식 정책 판정), pull_exists[a, s, e](어떤 lam에서든 pull),
    kappa[a, s, e](n = 1 띠의 K/(Delta H), 그 밖은 nan), kappa_eps[e] = (1/eps - 1)/ln(1/eps).
    """
    poisson = layer.publish == "poisson"
    nA, nS, nE, nL = len(a_grid), len(s_grid), len(eps_grid), len(lam_grid)
    label = np.zeros((nA, nS, nE, nL), np.int8)
    exists = np.zeros((nA, nS, nE), np.int8)
    kappa = np.full((nA, nS, nE), np.nan)
    for ia, a in enumerate(a_grid):
        for ie, eps in enumerate(eps_grid):
            cst = layer_consts(layer.rate, layer.period_s, jitter, poisson, a * layer.period_s, d_b, tau_r, eps)
            for i_s, s in enumerate(s_grid):
                sig = s * H
                L = -sig * _Z.inv_cdf(eps) + 2.0 * d_b
                pf = 2.0 * sig * _Z.inv_cdf(1.0 - eps / 2.0) <= cst["V"]
                p_x, p_miss = (eps / 2.0, eps) if pf else (0.0, 1.0)
                D, K = cost_coeffs(layer.rate, layer.size_bytes, c, cst["m"], L, p_x, cst["q_tr"])
                if D > 0 and cst["feasible"]:
                    kappa[ia, i_s, ie] = K / (D * H)
                for il, lam in enumerate(lam_grid):
                    mode, _ = decide_mode(layer.rate, layer.size_bytes, c, cst, lam, eps, H, L, p_x, p_miss)
                    label[ia, i_s, ie, il] = mode == "push"
                exists[ia, i_s, ie] = int((label[ia, i_s, ie] == 0).any())
    kappa_eps = np.array([(1.0 / e - 1.0) / math.log(1.0 / e) for e in eps_grid])
    return {"label": label, "pull_exists": exists, "kappa": kappa, "kappa_eps": kappa_eps}


def _phi(x, s, r, eta, q):
    e = math.exp(-r * x)
    return math.exp(-x) * ((1 + s) * (1 - e) + e + (x / eta) * ((s + 2) * e - (s + 1) * (1 + q)))


def x_star_exact(s, r, eta, q):
    """n = 1 띠 정리 4: Phi(x) = 1의 근(Phi 감소). s = S/c, r = L/H, eta = nu H, q = q_tr. 근이 없으면 0."""
    lo, hi = 1e-9, math.log(1 + s) + 1.0
    if _phi(lo, s, r, eta, q) < 1:
        return 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _phi(mid, s, r, eta, q) > 1:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def x_star_closed(s, r, eta, q):
    """닫힌 근사 min{x_L(kappa), ln(1 + s)}, kappa = s r + (1 - (1 + s) q)/eta. (min, x_L, x_inf)."""
    kappa = s * r + (1 - (1 + s) * q) / eta
    xL = 0.0 if kappa <= 1 + 1e-9 else _solve_x(kappa)
    xi = math.log(1 + s)
    return min(xL, xi), xL, xi


def r_eps(eps, s, eta, q):
    """pull 영역 존재 조건 r >= r_eps(정리 4). eps <= eps_min이면 None."""
    xe = math.log(1 / eps)
    den = s - (xe / eta) * (s + 2)
    if den == 0:
        return None
    y = ((1 + s) - 1 / eps - (xe / eta) * (s + 1) * (1 + q)) / den
    return None if not (0 < y < 1) else -math.log(y) / xe


def phase_grid_r(layer, a_grid, r_grid, eps_grid, lam_grid, H, W_of_eps, mu_e, zeta_of_eps, d_b, tau_r, c,
                 jitter):
    """상 그림(phase.axes): 축 (A/T, r = L/H), eps별 한 장. 판정은 정확식 decide_mode(lam 격자).

    label[a, r, e, l](1 = push), pull_exists[a, r, e], 경계 r_eps[e](n = 1 띠 닫힌 식),
    보조 sigma_over_H[r, e] = (r H - mu_e - 2 d_b)/(zeta_eps H)(fit 분포 모양 계수 zeta).
    W_of_eps는 fit의 오차 폭(미리 받기 판정용, r과 무관하게 고정).
    """
    poisson = layer.publish == "poisson"
    nA, nR, nE, nL = len(a_grid), len(r_grid), len(eps_grid), len(lam_grid)
    label = np.zeros((nA, nR, nE, nL), np.int8)
    exists = np.zeros((nA, nR, nE), np.int8)
    sig = np.full((nR, nE), np.nan)
    reps = np.full(nE, np.nan)
    s, eta = layer.size_bytes / c, layer.rate * H
    for ie, eps in enumerate(eps_grid):
        z = zeta_of_eps(eps)
        for ir, r in enumerate(r_grid):
            sig[ir, ie] = (r * H - mu_e - 2 * d_b) / (z * H) if z > 0 else np.nan
        cst0 = layer_consts(layer.rate, layer.period_s, jitter, poisson, 1.5 * layer.period_s, d_b, tau_r, eps)
        v = r_eps(eps, s, eta, cst0["q_tr"]) if layer.rate > 0 else None
        reps[ie] = np.nan if v is None else v
        for ia, a in enumerate(a_grid):
            cst = layer_consts(layer.rate, layer.period_s, jitter, poisson, a * layer.period_s, d_b, tau_r, eps)
            split = 4.0 if poisson else 2.0
            pf = W_of_eps(eps, split) <= cst["V"]
            p_x, p_miss = (eps / split, eps) if pf else (0.0, 1.0)
            for ir, r in enumerate(r_grid):
                for il, lam in enumerate(lam_grid):
                    mode, _ = decide_mode(layer.rate, layer.size_bytes, c, cst, lam, eps, H, r * H, p_x, p_miss)
                    label[ia, ir, ie, il] = mode == "push"
                exists[ia, ir, ie] = int((label[ia, ir, ie] == 0).any())
    return {"label": label, "pull_exists": exists, "r_eps": reps, "sigma_over_H": sig}


# ---------------------------------------------------------------- C1
def start_quantile(eps):
    """C1 분위수 수준 q = eps(eps.meaning = first_receive_late)."""
    if not 0.0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    return eps


def start_time_push(t_hat, F_inv, eps, d_b):
    """s* = t_hat + F^{-1}(eps) - 2 d_b. F_inv는 절대 오차(초)의 분위수 함수."""
    return t_hat + F_inv(eps) - 2.0 * d_b


# ---------------------------------------------------------------- 비교 방안
def statbound_fstar(G, tol=1e-12):
    """F^3 - 4(1+G)F^2 + 4(1+2G)F - 4G = 0 의 (1, 2) 근(Abolhassani 2024 식 13, Prop. 1)."""
    if G <= 0:
        return 2.0
    f = lambda F: F ** 3 - 4 * (1 + G) * F ** 2 + 4 * (1 + 2 * G) * F - 4 * G
    lo, hi = 1.0, 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def rea_ps(lams, A_hat, d_up, d_dl):
    """계층 하나의 토픽 요청률 lams에 대한 p_s(식 45와 반복 알고리즘).

    식 28 대응: p_s/R_UL -> p_s*d_up, 1/R_DL -> d_dl. 제약 식 40:
      sum[lam p d_up + 1/p] <= S + Lam (A_hat - d_dl)
    p = 1로 고정한 항목의 기여(lam d_up + 1)는 우변에서 뺀 뒤 나머지에 식 44, 45를 다시 적용한다.
    요청률 0인 토픽은 문제에서 뺀다(p = 1, 요청이 없어 영향 없음). 실현 불가면 남은 항목 p = 1.
    """
    lams = np.asarray(lams, dtype=np.float64)
    p = np.ones_like(lams)
    if not math.isfinite(A_hat):
        p[:] = 0.0
        return p
    act = lams > 0
    S = int(act.sum())
    if S == 0:
        return p
    Lam = lams[act].sum()
    C_total = S + Lam * (A_hat - d_dl)
    free = act.copy()
    while free.any():
        fixed = act & ~free
        C = C_total - (lams[fixed] * d_up + 1.0).sum()
        Y = C / np.sqrt(lams[free]).sum()
        disc = Y * Y - 4.0 * d_up
        if Y <= 0 or disc < 0:
            p[free] = 1.0
            break
        ph = 2.0 / (np.sqrt(lams[free]) * (Y + math.sqrt(disc)))
        over = ph >= 1.0
        idx = np.flatnonzero(free)
        if not over.any():
            p[idx] = ph
            break
        p[idx[over]] = 1.0
        free[idx[over]] = False
    return p


def rsuc_period(a_max, d_total, S=1):
    """RSUC 계층 토픽 갱신 주기 T = 2S(A_max - D)/(S + 3). A_max 무한이면 inf, A_max <= D이면 nan(실현 불가)."""
    if not math.isfinite(a_max):
        return math.inf
    if a_max <= d_total:
        return math.nan
    return 2.0 * S * (a_max - d_total) / (S + 3.0)
