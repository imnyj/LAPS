"""L0 policy/proposed.py: LayeredProxySub (제안 방안). design/c3_boundary.md v2의 C1, C2, C3를 따른다.

- C1(3.1절): push 시작 s* = t_hat + F_h^{-1}(eps) - 2 d_b (eps.meaning = first_receive_late).
- C1(3.2절, prefetch.rule = if_error_lt_valid): W_h(eps) = F^{-1}(1 - eps/2) - F^{-1}(eps/2) <= V 일 때만
  s_p = t_hat + F^{-1}(eps/2) - 2 d_b에 1회 prefetch(p_x <= eps/2, p_miss <= eps). 아니면 p_x = 0, p_miss = 1.
  V = A - d_b - tau_r - U_w(late.basis = a_max), U_w = T(1 + j)(주기), -ln(eps)/nu(T2, prefetch.valid).
- C2(4절): 경로상 RSU마다 예약, 재예측 때 갱신, 도착 기한 t_hat + F^{-1}(1 - eps)까지 안 오면 취소.
  종료 = 이탈 감지(end.rule = detect, RSU 쪽 처리).
- 재예측(C1-a): 경로 확인, 구역 진입, 구역 이탈마다 남은 RSU 전부를 다시 예측해 예약을 고친다(엔진이 부름).
  이미 시작된 구독 요구는 시작 시각을 바꾸지 않는다(net/rsu.py set_claim).
- C3(정리 1~3): 토픽(RSU, 구간) 창별 도착률 lam_w(fit seed 장기 도착률과 경로 보고 수를 섞음), 평균 체류 D_bar(H = D_bar + delta),
  평균 앞당김 L_bar(eps)로 analysis.boundary_time(= decide_mode: 실현 -> 첫 수신 제약 -> 정확식 바이트)이
  push/pull을 정한다. 진입 때(이미 도착) 판정은 첫 수신 제약 없이 바이트만 본다.
"""
import math

import numpy as np

from policy import analysis
from policy.base import Policy

REASONS = ("bytes", "eps", "infeasible", "nu0")


class LayeredProxySub(Policy):
    name = "Proposed"
    start_mean = False
    cam_lead0 = False     # 12-03 변형 C: CAM 계층은 빈 구간에 발행이 없으므로 push 바이트에서 앞당김 L을 0으로
    skip_rule = False     # 12-03 변형 C2: N(c0) <= 1이 과반이면 push
    arrive_end = False    # 12-03 변형 H: 첫 수신 제약(eps)으로 정한 push는 도착까지만 구독하고 체류 중에는 pull
    tunable = True
    needs_prediction = True
    sends_route = True

    def setup(self, eng):
        self.W = float(self.cfg.proposed["window_s"])
        self.nb = int(math.ceil((eng.t_end + 4 * 3600) / self.W)) + 1
        self.hist = {}                                       # (rsu, tid) -> 창별 예측 도착 수
        self.bin_of = {}                                     # (vid, rsu, tid) -> 창 번호
        self.level = analysis.start_quantile(self.eps)
        self.db = eng.backhaul.delay_s
        self.delta = self.cfg.leave_detect_s
        self.c = self.cfg.ctrl_B
        self.cst = [analysis.layer_consts(L.rate, L.period_s, self.cfg.jitter_frac, L.publish == "poisson",
                                          L.a_max, self.db, eng.radio[li], self.eps, eng.lead[li])
                    for li, L in enumerate(self.layers)]
        lq = eng.stats.get("lead_q") if eng.stats is not None else None
        self.lead_q = np.asarray(lq) if lq is not None else None        # 보고(출발)에서 도착까지 시간 분위수
        self.n_mode = np.zeros((self.nL, 2), np.int64)       # [계층, push/pull] 판정 수(도착 전 예측 판정)
        self.n_reason = np.zeros((self.nL, len(REASONS)), np.int64)
        self.n_prefetch = 0
        return []

    def report(self):
        out = {}
        for li, L in enumerate(self.layers):
            tot = self.n_mode[li].sum()
            out[f"push_frac_{L.name}"] = float(self.n_mode[li, 0] / tot) if tot else math.nan
            for k, r in enumerate(REASONS):
                out[f"why_{r}_{L.name}"] = int(self.n_reason[li, k])
        out["n_prefetch"] = int(self.n_prefetch)
        return out

    def _bin(self, t):
        return int(min(max(t, 0.0) // self.W, self.nb - 1))

    def _move(self, vid, r, tid, t_mean):
        key = (vid, r, tid)
        h = self.hist.get((r, tid))
        if h is None:
            h = self.hist[r, tid] = np.zeros(self.nb, np.int32)
        old = self.bin_of.get(key)
        if old is not None:
            h[old] -= 1
        if t_mean is None:
            self.bin_of.pop(key, None)
            return
        b = self._bin(t_mean)
        h[b] += 1
        self.bin_of[key] = b

    def _p_unreported(self, dt):
        if self.lead_q is None or len(self.lead_q) == 0:
            return 0.0
        return float(np.searchsorted(self.lead_q, dt, side="right")) / len(self.lead_q)

    def _mode(self, eng, r, tid, li, t_ref, p_x, p_miss, eps_constraint, count=True):
        """[C3-a] 창 lam_w와 토픽 통계(fit seed)로 push/pull."""
        h = self.hist.get((r, tid))
        lam_now = (h[self._bin(t_ref)] if h is not None else 0) / self.W
        # lam_hat = lam_보고 + Lambda_fit * P(아직 보고 전)(c3_boundary v3 Q4, 사용자 결정 2026-11-11).
        # P(아직 보고 전) = P(보고~도착 시간 < 지금~창 시각): fit seed의 보고~도착 시간 분포
        lam = lam_now + eng.topic_rate(r, tid) * self._p_unreported(max(t_ref - eng.now, 0.0))
        H = eng.topic_dwell(r, tid) + self.delta
        L_bar = eng.topic_lead(r, tid, self.eps)
        if self.cam_lead0 and self.layers[li].publish == "cam":
            L_bar = 0.0
        nd = self.cst[li]["n_dist"]
        if self.skip_rule and self.layers[li].publish == "cam" and self.cst[li]["feasible"] and nd and nd.get(0, 0.0) + nd.get(1, 0.0) > 0.5:
            # 변형 C2(12-04 critic 중요-1: CAM 계층만): 연속 pull이 판을 건너뛰지 못하면(N(c0) <= 1이 과반) pull은 바이트를 줄이지 못하므로 push
            self._why = "bytes"
            if count:
                self.n_mode[li, 0] += 1
                self.n_reason[li, 0] += 1
            return "push"
        mode, why = analysis.boundary_time(lam, self.layers[li], self.cst[li], self.eps, H, L_bar, p_x, p_miss,
                                           self.c, eps_constraint)
        self._why = why
        if count:
            self.n_mode[li, 0 if mode == "push" else 1] += 1
            self.n_reason[li, REASONS.index(why)] += 1
        return mode

    def on_prediction_update(self, veh, t, preds, eng):
        out = []
        for p in preds:
            r, t_hat = p["rsu"], p["t_mean"]
            # [C1-a] 다음 RSU 도착 분포: 절대 오차 분위수 F^{-1}(level) = q(level) - t_hat
            F_inv = lambda level, q=p["q"], th=t_hat: q(level) - th
            if self.start_mean:   # G7 ablation: 오차 분위수 대신 예측 평균에서 2 d_b 앞당겨 시작
                s_push = max(t_hat - 2.0 * self.db, t)
            else:
                s_push = max(analysis.start_time_push(t_hat, F_inv, self.level, self.db), t)
            deadline = max(t_hat + F_inv(1.0 - self.level), t)    # [C2-a] 도착 기한(미도착 취소)
            plans = [analysis.prefetch_plan(F_inv, self.eps, self.cst[li]["V"], t_hat, self.db,
                                            4.0 if self.layers[li].publish == "poisson" else 2.0)
                     for li in range(self.nL)]
            key = (veh.vid, int(p["j"]))                              # 요구 키(차량, 계획 j), critic R-1
            for tid in p["tids"]:
                self._move(key, r, tid, t_hat)
                for li in range(self.nL):
                    pf, s_p, p_x, p_miss = plans[li]
                    if self._mode(eng, r, tid, li, t_hat, p_x, p_miss, True) == "push":
                        # [C1-b] 시작 s* = t_hat + F^{-1}(eps) - 2 d_b
                        out.append(("claim", r, tid, li, key, s_push, deadline,
                                    int(self.arrive_end) if self._why == "eps" else 0))
                    else:
                        # [C3-b] pull 구간: 구독하지 않고 규칙이 허락하면 도착 전 1회 prefetch, 체류 중 만료 재요청
                        out.append(("unclaim", r, tid, li, key))
                        if pf:
                            self.n_prefetch += 1
                            out.append(("pull_at", r, tid, li, max(s_p, t), t_hat))
        return out

    def on_enter(self, veh, vi, rsu, t, eng):
        out = []
        key = (veh.vid, int(eng.vis_k[vi]))
        for _, tid in eng.vis_dem[vi]:
            for li in range(self.nL):
                if self._mode(eng, rsu, tid, li, t, 0.0, 0.0, False, count=False) == "push":
                    out.append(("claim", rsu, tid, li, key, t, None))   # 늦게 온 차량도 바로 구독
            self._move(key, rsu, tid, None)
        return ["fresh"] * self.nL, out


class LayeredProxySubMean(LayeredProxySub):
    """G7 ablation: 구독 시작만 예측 평균 - 2 d_b로 바꾼 변형(미도착 취소 기한, prefetch, 모드 판정은 같다)."""
    name = "ProposedMean"
    start_mean = True


class LayeredProxySubC(LayeredProxySub):
    """12-03 변형 C: CAM 계층(T4)의 push 바이트에서 앞당김 L을 0으로 둔다(빈 구간에는 발행이 없다)."""
    name = "ProposedC"
    cam_lead0 = True


class LayeredProxySubH(LayeredProxySub):
    """12-03 변형 H: C + 첫 수신 제약으로 정한 push는 도착까지만 구독하고 체류 중에는 pull로 갱신한다."""
    name = "ProposedH"
    cam_lead0 = True
    arrive_end = True


class LayeredProxySubHo(LayeredProxySub):
    """12-03 변형 Ho: H에서 C를 뺀 것(도착까지만 구독만 적용, ablation)."""
    name = "ProposedHo"
    arrive_end = True


class LayeredProxySubC2(LayeredProxySub):
    """12-03 변형 C2: 연속 pull 간격 m이 발행 간격과 같아 판을 건너뛰지 못하면(N(c0) <= 1이 과반) push."""
    name = "ProposedC2"
    skip_rule = True


class LayeredProxySubD(LayeredProxySub):
    """12-03 변형 D: C2 + 첫 수신 제약으로 고른 구독은 도착 전, 토픽에 다른 차량이 없을 때만 유지한다.
    다른 차량이 있으면 그 차량의 만료 pull이 사본을 한도 안으로 유지하고, 도착 뒤에는 pull로 갱신한다."""
    name = "ProposedD"
    skip_rule = True
    arrive_end = 2


class LayeredProxySubDMean(LayeredProxySubD):
    """12-07 G7 ablation을 D 기준으로: D와 같고 구독 시작만 평균 예측(start_mean)."""
    name = "ProposedDMean"
    start_mean = True
