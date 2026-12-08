"""L0 policy/baselines.py: PullOnly, EarlySub, RSUC, ReA, StatBound, Oracle (comparative_methods.md).

토픽 단위(topic.unit)와 무관하게 쓰도록 결정은 (RSU, 토픽 번호 tid, 계층)으로 낸다.
pull 계열(PullOnly, ReA, StatBound pull 그룹)은 pull.refresh=on_expiry이면 보유 판이 한도에 닿을 때
구역 안에서 다시 요청한다(Policy.on_expiry, Q3).
"""
import math

import numpy as np

from policy import analysis
from policy.base import Policy


class PullOnly(Policy):
    """B1: 구독 없음. 진입 때 사본이 없거나 AoI > A_max이면 1회 pull(사본 재사용 허용), 만료 때 재요청."""
    name = "PullOnly"


class EarlySub(Policy):
    """B2: 경로 확정(출발) 즉시 경로상 모든 RSU가 수요 토픽 모든 계층을 구독, 이탈 감지에 해제
    (다른 차량 있으면 유지). Subscribe 답이 초기 pull 역할을 한다."""
    name = "EarlySub"
    sends_route = True

    def on_route_known(self, veh, t, eng):
        return [("claim", r, tid, li, (veh.vid, j), t, None)
                for j, r, _, _ in veh.plan() for tid in eng.plan_topics(j) for li in range(self.nL)]


class Oracle(Policy):
    """B5: 실제 도착 시각을 안다. 도착 2d_b 전에 구독해 도착 순간 판을 맞추고 이탈(감지)까지 유지(U3)."""
    name = "Oracle"

    def on_route_known(self, veh, t, eng):
        lead = 2.0 * eng.backhaul.delay_s + 1e-6
        out = []
        for vi in veh.visits:
            r = int(eng.vis_rsu[vi])
            ts = max(t, float(eng.vis_t_in[vi]) - lead)
            key = (veh.vid, int(eng.vis_k[vi]))
            out += [("claim", r, tid, li, key, ts, None) for _, tid in eng.vis_dem[vi] for li in range(self.nL)]
        return out


class RSUC(Policy):
    """B3a: 모든 RSU가 자기 구역 토픽을 계층별 round-robin으로 상시 갱신. 토픽당 주기
    T = knob * 2S(A-D)/(S+3), S = 그 RSU의 계층 토픽 수, 토픽 i는 위상 phase + iT/S.
    진입 차량에는 사본을 그대로 준다(pull, 만료 재요청 없음)."""
    name = "RSUC"
    tunable = True

    def setup(self, eng):
        t_end = eng.t_end
        for r, rsu in enumerate(eng.rsus):
            S = rsu.n_topics
            for li, L in enumerate(self.layers):
                D = eng.backhaul.delay_s + eng.radio[li]
                T = analysis.rsuc_period(L.a_max, D, S)
                if math.isnan(T):
                    eng.flags.append(f"RSUC infeasible {L.name}")
                    T = D
                T = T * self.knob
                phase = 0.0 if math.isinf(T) else self.rng.uniform(0.0, T)
                for tid in range(S):
                    if math.isinf(T):
                        f = np.array([0.0])
                    else:
                        f = np.arange(phase + tid * T / S, t_end, T)
                    rsu.set_periodic(tid, li, f)
        return []

    def on_enter(self, veh, vi, rsu, t, eng):
        return ["any"] * self.nL, []

    def on_expiry(self, rsu, tid, layer, t, eng):
        return None


class ReA(Policy):
    """B3b: 요청(진입, 만료 재요청)마다 확률 p로 원 서버에서 pull, 아니면 사본.
    p는 계층별 식 45(Â = knob * A_max, 그 계층의 모든 토픽과 토픽별 수요율)."""
    name = "ReA"
    tunable = True

    def setup(self, eng):
        keys = [(r, tid) for r, rsu in enumerate(eng.rsus) for tid in range(rsu.n_topics)]
        lam = np.array([eng.topic_rate(r, tid) for r, tid in keys])
        self.p = {}
        for li, L in enumerate(self.layers):
            ps = analysis.rea_ps(lam, self.knob * L.a_max, eng.backhaul.delay_s, eng.radio[li])
            for (r, tid), p in zip(keys, ps):
                self.p[r, tid, li] = p
        return []

    def on_enter(self, veh, vi, rsu, t, eng):
        # 방문의 토픽들이 같은 모드를 쓰므로 첫 토픽의 p를 쓴다(구간 토픽 수요율은 거의 같다)
        tid = eng.vis_dem[vi][0][1] if eng.vis_dem[vi] else 0
        u = self.rng.random(self.nL)
        return ["pull" if u[li] < self.p.get((rsu, tid, li), 1.0) else "any_or_pull" for li in range(self.nL)], []

    def on_expiry(self, rsu, tid, layer, t, eng):
        return "pull" if self.rng.random() < self.p.get((rsu, tid, layer), 1.0) else "skip"


class StatBound(Policy):
    """B4: 토픽마다 y = Lambda_k / nu_l 을 한 번 계산해 고정. y > f*(G), G = 4 c_f / c_a 이면 상시 구독,
    아니면 pull 그룹(진입 때 사본 AoI > A_max이면 pull, 만료 재요청). c_f = Data + PullReq 바이트."""
    name = "StatBound"
    tunable = True

    @staticmethod
    def push_matrix(lam, layers, ctrl_B, c_a):
        """[토픽, 계층] push 그룹 여부. lam은 토픽별 수요율."""
        push = np.zeros((len(lam), len(layers)), bool)
        for li, L in enumerate(layers):
            fstar = analysis.statbound_fstar(4.0 * (L.size_bytes + ctrl_B) / c_a)
            for k in range(len(lam)):
                y = math.inf if L.rate <= 0 else lam[k] / L.rate
                push[k, li] = y > fstar
        return push

    def setup(self, eng):
        keys = [(r, tid) for r, rsu in enumerate(eng.rsus) for tid in range(rsu.n_topics)]
        lam = np.array([eng.topic_rate(r, tid) for r, tid in keys])
        self.push = self.push_matrix(lam, self.layers, self.cfg.ctrl_B, self.knob)
        return [("claim", keys[k][0], keys[k][1], int(li), (-1, None), 0.0, math.inf)
                for k, li in zip(*np.nonzero(self.push))]

    @staticmethod
    def signature(push):
        return "".join("1" if x else "0" for x in np.asarray(push).ravel())


BASELINES = {c.name: c for c in (PullOnly, EarlySub, RSUC, ReA, StatBound, Oracle)}
