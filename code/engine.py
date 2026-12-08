"""L0 engine.py: 사건 큐와 처리 루프(이산 사건, 우선순위 큐).

수요 = (차량 방문, 토픽 tid). topic.unit=edge_dir이면 방문마다 구역 안 자기 경로 구간 토픽(보통 2개),
zone이면 구역 토픽 1개다. 수요 시간(demand.until): edge_exit이면 진입부터 그 구간을 벗어날 때까지
(들어오는 구간은 노드 통과 시각, 나가는 구간은 구역 이탈), zone_exit이면 구역 체류 [t_in, t_out].
이탈은 차량 쪽(EXIT, 예측 갱신)과 RSU 감지(DETECT = EXIT + leave.detect_s, 구독 요구 반영)로 나눈다.
"""
import heapq
import math
from typing import NamedTuple

import numpy as np

from ldm.publisher import Publisher
from metrics import MetricBook
from net.backhaul import Backhaul
from net.messages import PredUpdate, RouteReport
from net.rsu import RsuBroker
from net.vehicle import Vehicle

INF = math.inf
MAX_SAME_TIME = 200000      # 같은 시각 사건 수 가드(정상 실행에서는 수백 개 이하)


class Event(NamedTuple):
    """큐 항목. 시각, 같은 시각 우선순위(사건 종류), 넣은 순서, 내용."""
    t: float
    prio: int
    seq: int
    data: tuple


def _count_in_union(ts, a, b):
    """정렬된 시각 ts 중 구간 [a_i, b_i)들의 합집합 안에 드는 개수(무선 방송 횟수 집계용)."""
    if len(ts) == 0 or len(a) == 0:
        return 0
    o = np.argsort(a)
    a, b = np.asarray(a, float)[o], np.asarray(b, float)[o]
    hi = np.maximum.accumulate(b)
    start = np.r_[True, a[1:] > hi[:-1]]
    lo_m = a[start]
    end_idx = np.r_[np.flatnonzero(start)[1:] - 1, len(a) - 1]
    hi_m = hi[end_idx]
    ts = np.asarray(ts, float)
    return int((np.searchsorted(ts, hi_m, side="left") - np.searchsorted(ts, lo_m, side="left")).sum())


class Engine:
    # 같은 시각이면 RSU 수신 -> 구독 확인 -> 경로 -> 진입 -> 이탈 -> 이탈 감지 -> 예약 pull -> 만료 순서
    PULL_DONE, SUB_CHECK, ROUTE, ENTER, EXIT, DETECT, PULL_AT, EXPIRE, DEM_END = range(9)

    def __init__(self, cfg, layers, ze, policy, predictor, seed, stats=None, cam=None):
        self.cfg, self.layers, self.policy, self.predictor = cfg, layers, policy, predictor
        self.seed = int(seed)
        self.n_rsu = len(ze["rsu_xy"])
        self.t_end = float(min(cfg.sim_s, ze["info"]["n_steps"]))
        self.book = MetricBook(layers, cfg.warmup_s, self.t_end)
        self.backhaul = Backhaul(cfg.backhaul["delay_s"], cfg, self.book)
        self.radio = [cfg.radio_delay(li) for li in range(len(layers))]
        toff0, tedge0 = ze["topic_off"], ze["topic_edge"]
        self.publisher = Publisher(layers, seed, self.t_end, cfg.jitter_frac, cam=cam,
                                   topic_edges=[list(tedge0[toff0[r]:toff0[r + 1]]) for r in range(self.n_rsu)])
        self.expiry_off = cfg.pull_refresh != "on_expiry"
        self.fast_chain = True       # 만료 재요청 사슬 단축(결과 같음, tests/test_engine.py 대조 시험)
        self.lead = [cfg.pull_lead_s(li) for li in range(len(layers))]           # pull.lead g
        # 새 판이 생길 때까지 서버에 요청을 걸어 두는 계층(long-poll): T2 포아송, T4 CAM(LP1-07, 정지 구간에서
        # 같은 판만 돌아와 만료 재요청이 왕복마다 되풀이되는 것을 막는다)
        self.hold = [(cfg.t2_pull_hold == "until_new" and L.publish == "poisson") or L.publish == "cam" for L in layers]
        self.stats = stats                                                         # stats.from_fit
        self.flags = []
        # 토픽 배치: RSU별 토픽 번호 tid -> meta edge(zone이면 tid 0 하나)
        self.edge_unit = cfg.topic_unit == "edge_dir"
        toff, tedge = ze["topic_off"], ze["topic_edge"]
        self.topic_edges = [list(tedge[toff[r]:toff[r + 1]]) for r in range(self.n_rsu)]
        self.edge_tid = {int(e): (r, i) for r in range(self.n_rsu) for i, e in enumerate(self.topic_edges[r])}
        n_top = [len(x) if self.edge_unit else 1 for x in self.topic_edges]
        self.rsus = [RsuBroker(r, self, n_top[r]) for r in range(self.n_rsu)]
        # 구역 사건
        self.plan_rsu, self.plan_s_in, self.plan_s_out = ze["plan_rsu"], ze["plan_s_in"], ze["plan_s_out"]
        self.plan_edge_off, self.plan_edges = ze["plan_edge_off"], ze["plan_edges"]
        self.plan_edge_role = ze["plan_edge_role"]
        self.vis_rsu, self.vis_k = ze["vis_rsu"], ze["vis_k"]
        self.vis_t_in, self.vis_t_out = ze["vis_t_in"], ze["vis_t_out"]
        self.vis_c_in, self.vis_v_in, self.vis_v_out = ze["vis_c_in"], ze["vis_v_in"], ze["vis_v_out"]
        self.vis_veh = ze["vis_veh"]
        self.vis_vid = ze["veh_vid"][self.vis_veh].astype(np.int64)
        off = ze["veh_plan_off"]
        self.vehicles = [Vehicle(g, ze["veh_vid"][g], ze["veh_t_known"][g], ze["veh_s0"][g], ze["veh_v0"][g],
                                 off[g], off[g + 1], self) for g in range(len(ze["veh_vid"]))]
        for vi, g in enumerate(self.vis_veh):
            self.vehicles[g].visits.append(vi)
        # 수요 = (방문, 토픽), 수요 끝 시각
        dv, dt, de = [], [], []
        self.vis_dem = []
        until_edge = cfg.demand_until == "edge_exit"
        t_node = ze["vis_t_node"]
        for vi in range(len(self.vis_rsu)):
            tr = self.plan_topic_roles(int(self.vis_k[vi]))
            self.vis_dem.append([(len(dv) + i, tid) for i, (tid, _) in enumerate(tr)])
            for tid, role in tr:
                dv.append(vi)
                dt.append(tid)
                de.append(float(t_node[vi]) if (until_edge and role == 0) else float(self.vis_t_out[vi]))
        self.dem_vis = np.asarray(dv, np.int64)
        self.dem_tid = np.asarray(dt, np.int64)
        self.dem_t_out = np.asarray(de, np.float64)
        self.dem_plan = self.vis_k[self.dem_vis] if len(dv) else np.zeros(0, np.int64)   # 요구 키 (vid, j)
        self.dem_vid = self.vis_vid[self.dem_vis] if len(dv) else np.zeros(0, np.int64)
        self.tf = np.full((len(dv), len(layers)), INF)
        self._q = []
        self._seq = 0
        self.n_events = 0
        self.now = 0.0

    # ---------- 토픽 ----------
    def plan_topic_roles(self, j):
        """계획 j(경로상 RSU 하나)의 수요 [(토픽 번호, 역할)]. 역할 0 = 들어오는 구간, 1 = 나가는 구간.
        zone 단위이면 [(0, 1)](구역 체류 내내)."""
        if not self.edge_unit:
            return [(0, 1)]
        if j < 0:
            return []
        r = int(self.plan_rsu[j])
        out = []
        a, b = self.plan_edge_off[j], self.plan_edge_off[j + 1]
        for e, role in zip(self.plan_edges[a:b], self.plan_edge_role[a:b]):
            rt = self.edge_tid.get(int(e))
            if rt is not None and rt[0] == r:
                out.append((rt[1], int(role)))
        return out

    def plan_topics(self, j):
        """계획 j의 수요 토픽 번호 목록."""
        return [tid for tid, _ in self.plan_topic_roles(j)]

    def visit_topics(self, vi):
        return self.plan_topics(int(self.vis_k[vi]))

    def topic_rate(self, r, tid):
        """토픽 장기 평균 수요 도착률(fit seed 추정)."""
        P = self.predictor
        if self.edge_unit:
            e = self.topic_edges[r][tid]
            return float(P.lam_edge[e]) if e < len(P.lam_edge) else 0.0
        return float(P.lam_r[r])

    def topic_dwell(self, r, tid):
        """토픽 평균 체류 D_bar(fit seed)."""
        st = self.stats
        if self.edge_unit:
            e = self.topic_edges[r][tid]
            return float(st["D_edge"][e]) if e < len(st["D_edge"]) else float(st["D_all"])
        return float(st["D_rsu"][r])

    def topic_lead(self, r, tid, eps):
        """토픽 평균 앞당김 L_bar(eps)(fit seed, eps_sweep 값마다)."""
        st = self.stats
        j = int(np.argmin(np.abs(st["eps"] - eps)))
        if self.edge_unit:
            e = self.topic_edges[r][tid]
            return float(st["L_edge"][e, j]) if e < len(st["L_edge"]) else float(st["L_all"][j])
        return float(st["L_rsu"][r, j])

    def push(self, t, kind, data=()):
        """사건을 큐에 넣는다."""
        self._seq += 1
        heapq.heappush(self._q, Event(t, kind, self._seq, data))

    # ---------- 예측 ----------
    def send_pred_update(self, veh, t, k):
        """[LP1-03] 서빙 RSU가 경로상 남은 RSU마다 PredUpdate(제어 메시지 1건)를 백홀로 보낸다."""
        n = veh.j1 - (k + 1)
        if n > 0:
            self.backhaul.send(t, PredUpdate, None, n)
        return max(n, 0)

    def predictions(self, veh, t, s_now, v_now, j_from):
        """경로상 남은 RSU(j_from 이후)의 도착 분포, 체류 상한 분위수 함수, 수요 토픽."""
        out = []
        P = self.predictor
        for h, (j, r, s_in, s_out) in enumerate(veh.plan(j_from), start=1):
            t_mean, q = P.predict(t, s_now, v_now, s_in, h)
            d = (s_out - s_in) / max(v_now if np.isfinite(v_now) else P.v_fallback, P.v_floor)
            out.append({"rsu": r, "j": j, "hop": h, "t_mean": t_mean, "q": q, "tids": self.plan_topics(j),
                        "dwell_q": (lambda level, d=d: d * (1.0 + P.dwell_quantile(level)))})
        return out

    # ---------- 실행 ----------
    def run(self):
        # [R1] 구역 사건(경로 확인, 진입, 이탈, 이탈 감지)을 큐에 넣는다. 발행은 Publisher 배열로 정해져 있다
        for veh in self.vehicles:
            self.push(veh.t_known, self.ROUTE, (veh.g,))
        det = self.cfg.leave_detect_s
        for vi in range(len(self.vis_rsu)):
            self.push(float(self.vis_t_in[vi]), self.ENTER, (vi,))
            self.push(float(self.vis_t_out[vi]), self.EXIT, (vi,))
            self.push(float(self.vis_t_out[vi]) + det, self.DETECT, (vi,))
            for d, tid in self.vis_dem[vi]:              # 먼저 끝나는 수요(들어오는 구간)는 따로 감지
                if self.dem_t_out[d] < self.vis_t_out[vi]:
                    self.push(float(self.dem_t_out[d]) + det, self.DEM_END, (vi, d, tid))
        self.apply_decisions(self.policy.setup(self), 0.0)
        # [R2] 시각 순으로 꺼내 처리한다
        same = 0
        while self._q:
            t, kind, _, data = heapq.heappop(self._q)
            if t > self.t_end:
                break
            self.n_events += 1
            if t == self.now and self.n_events > 1:          # 같은 시각 사건이 끝없이 생기는지 감시
                same += 1
                if same > MAX_SAME_TIME:
                    raise RuntimeError(f"같은 시각 {t} 사건이 {MAX_SAME_TIME}개를 넘음(무한 재예약 의심)")
            else:
                same = 0
            self.now = t
            self.dispatch(t, kind, data)
        # [R4] 종료: 열린 구독을 닫고 지표를 계산한다(예열 구간은 MetricBook 창으로 제외)
        for rsu in self.rsus:
            rsu.close(self.t_end)
        return self.finalize()

    def dispatch(self, t, kind, data):
        pol = self.policy
        if kind == self.PULL_DONE:
            self.rsus[data[0]].on_pull_done(data[1], data[2], t)
        elif kind == self.SUB_CHECK:
            r, tid, li, vid, token = data
            self.rsus[r].check_claim(tid, li, vid, token, t)
        elif kind == self.EXPIRE:
            r, tid, li, token = data
            self.rsus[r].on_expire(tid, li, token, t)
        elif kind == self.ROUTE:
            veh = self.vehicles[data[0]]
            if pol.sends_route:
                n = veh.j1 - veh.j0
                if n:
                    self.backhaul.send(t, RouteReport, None, n)
            dec = pol.on_route_known(veh, t, self)
            if pol.needs_prediction:
                dec += pol.on_prediction_update(veh, t, self.predictions(veh, t, veh.s0, veh.v0, veh.j0), self)
            self.apply_decisions(dec, t)
        elif kind == self.ENTER:
            vi = data[0]
            veh = self.vehicles[self.vis_veh[vi]]
            r = int(self.vis_rsu[vi])
            veh.enter(vi)
            modes, dec = pol.on_enter(veh, vi, r, t, self)
            k = int(self.vis_k[vi])
            if pol.needs_prediction and k >= 0:
                self.send_pred_update(veh, t, k)
                dec += pol.on_prediction_update(
                    veh, t, self.predictions(veh, t, float(self.plan_s_in[k]), float(self.vis_v_in[vi]), k + 1), self)
            self.apply_decisions(dec, t)
            self.rsus[r].on_vehicle_enter(self.vis_dem[vi], veh.vid, t, modes)
        elif kind == self.EXIT:
            vi = data[0]
            veh = self.vehicles[self.vis_veh[vi]]
            veh.leave(vi)
            k = int(self.vis_k[vi])
            if pol.needs_prediction and k >= 0:
                self.send_pred_update(veh, t, k)
                self.apply_decisions(pol.on_prediction_update(
                    veh, t, self.predictions(veh, t, float(self.plan_s_out[k]), float(self.vis_v_out[vi]), k + 1),
                    self), t)
        elif kind == self.DETECT:
            vi = data[0]
            veh = self.vehicles[self.vis_veh[vi]]
            r = int(self.vis_rsu[vi])
            self.rsus[r].on_vehicle_leave(veh.vid, self.vis_dem[vi], t)
            self.apply_decisions(pol.on_leave(veh, vi, r, t, self), t)
        elif kind == self.DEM_END:
            vi, d, tid = data
            self.rsus[int(self.vis_rsu[vi])].on_vehicle_leave(int(self.vis_vid[vi]), [(d, tid)], t)
        elif kind == self.PULL_AT:
            r, tid, li, t_hat = data
            self.rsus[r].prefetch(tid, li, t, t_hat)

    def apply_decisions(self, decisions, t):
        """[R3] 정책 결정(구독 시작, 종료, pull 예약)을 RSU 상태와 새 사건으로 바꾼다."""
        for d in decisions:
            kind = d[0]
            if kind == "claim":
                _, r, tid, li, vid, ts, te = d[:7]
                times, token = self.rsus[r].set_claim(tid, li, vid, ts, te, t, len(d) > 7 and d[7])
                for x in times:
                    self.push(x, self.SUB_CHECK, (r, tid, li, vid, token))
            elif kind == "unclaim":
                _, r, tid, li, vid = d
                self.rsus[r].drop_claim(tid, li, vid, t)
            elif kind == "pull_at":
                _, r, tid, li, tp, t_hat = d
                self.push(max(tp, t), self.PULL_AT, (r, tid, li, t_hat))
            else:
                raise ValueError(f"unknown decision {kind}")

    def finalize(self):
        book = self.book
        aos = self.cfg.viol_def == "aos"
        dem_rsu = self.vis_rsu[self.dem_vis] if len(self.dem_vis) else np.zeros(0, np.int64)
        t_in, t_out = self.vis_t_in[self.dem_vis], self.dem_t_out
        real = self.vis_c_in[self.dem_vis] == 0
        order = np.lexsort((self.dem_tid, dem_rsu))
        keys = np.stack([dem_rsu[order], self.dem_tid[order]], axis=1) if len(order) else np.zeros((0, 2), int)
        cut = np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1 if len(order) else []
        for grp in np.split(order, cut):
            if len(grp) == 0:
                continue
            r, tid = int(dem_rsu[grp[0]]), int(self.dem_tid[grp[0]])
            rsu = self.rsus[r]
            for li in range(len(self.layers)):
                tl_t, tl_g = rsu.forward(tid, li, self.radio[li])
                pubs = rsu.pubs(tid, li)
                book.radio_bytes[li] += self.layers[li].size_bytes * (
                    len(grp) + _count_in_union(tl_t, t_in[grp], t_out[grp]))
                nxt = None
                if aos:
                    j = np.searchsorted(pubs, tl_g, side="right")
                    # AoS 위반 시작 = 다음 판이 구독으로 차량에 닿을 수 있는 시각(생성 + d_b + 무선 지연, LP1-07).
                    # CAM 발행처럼 판 간격이 A보다 길면, 전달 지연만큼의 피할 수 없는 구간을 위반으로 세지 않는다
                    nxt = np.where(j < len(pubs), pubs[np.minimum(j, len(pubs) - 1)] + rsu.db + self.radio[li], INF)
                book.on_age_segment(li, tl_t, tl_g, t_in[grp], t_out[grp], self.tf[grp, li],
                                    floor_tl=(pubs, pubs), tl_next=nxt)
                g2 = grp[real[grp]]
                # late.basis = a_max: 진입 순간 RSU 사본(= 진입 때 전달된 판)의 AoI <= A_max인가
                if len(tl_t):
                    k = np.searchsorted(tl_t, t_in[g2] + self.radio[li], side="right") - 1
                    g_at = np.where(k >= 0, tl_g[np.maximum(k, 0)], -INF)
                else:
                    g_at = np.full(len(g2), -INF)
                with np.errstate(invalid="ignore"):
                    fresh = (t_in[g2] - g_at) <= self.layers[li].a_max
                # 서버 하한(AoS와 같은 기준, 11-21 수정): 진입 시각까지 RSU에 닿을 수 있었던 최신 판(생성 <= t_in - d_b)의
                # 진입 순간 AoI가 A_max를 넘으면, 어떤 방안도 신선한 판을 줄 수 없으므로 늦음으로 세지 않는다.
                # 빈 구간에서 CAM이 발행되지 않아 서버 판 자체가 오래된 경우다. 이전 규칙(더 새 판의 생성 시각만 봄)은
                # 수신 시각이 늦은 경우를 빼지 못해 Oracle의 late_T4가 9.5%였다(runs_v2).
                exempt = None
                if len(pubs):
                    j = np.searchsorted(pubs, t_in[g2] - rsu.db, side="right") - 1
                    p_star = np.where(j >= 0, pubs[np.maximum(j, 0)], -INF)
                    with np.errstate(invalid="ignore"):
                        exempt = (t_in[g2] - p_star) > self.layers[li].a_max
                book.on_first_receive(li, t_in[g2], t_out[g2], self.tf[g2, li], self.radio[li], fresh, exempt)
        out = book.summary()
        out["n_events"] = self.n_events
        out["n_demands"] = int(len(self.dem_vis))
        out.update(self.policy.report())
        out["flags"] = ";".join(self.flags)
        return out
