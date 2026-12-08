"""L0 mobility/predictor.py: 도착, 이탈 시각 예측과 오차 분포.

예측: 남은 경로 거리 / 최근 평균 속도. 오차 분포는 fit seed에서만 추정한다(평가 seed 누수 금지).
상대 오차 e = 실제 소요 / 예측 소요 - 1 의 경험 분위수를 남은 RSU 수(hop)별로 둔다.
예측 시점은 엔진과 같다: 경로 확인(차량 등장), 구역 진입, 구역 이탈.
"""
import json
import os
from pathlib import Path

import numpy as np

LEVELS = np.linspace(0.0, 1.0, 2001)


def predict_tau(s_now, v_now, s_target, v_fallback, v_floor):
    v = v_now if np.isfinite(v_now) else v_fallback
    return max(s_target - s_now, 0.0) / max(v, v_floor)


def _decision_samples(ze, v_fallback, v_floor, n_buckets):
    """(hop, 예측 소요, 실제 소요) 표본과 (예측 체류, 실제 체류) 표본."""
    off = ze["veh_plan_off"]
    s_in, s_out = ze["plan_s_in"], ze["plan_s_out"]
    arr = np.full(len(s_in), np.nan)
    ok = (ze["vis_k"] >= 0) & (ze["vis_c_in"] == 0)
    arr[ze["vis_k"][ok]] = ze["vis_t_in"][ok]
    hops, pred, act = [], [], []
    dw_pred, dw_act = [], []

    def add(t, s, v, j0, j1, h0):
        for j in range(j0, j1):
            if not np.isfinite(arr[j]):
                continue
            tau = predict_tau(s, v, s_in[j], v_fallback, v_floor)
            if tau < 1e-3:
                continue
            hops.append(min(j - j0 + h0, n_buckets))
            pred.append(tau)
            act.append(arr[j] - t)

    for g in range(len(ze["veh_vid"])):
        add(ze["veh_t_known"][g], ze["veh_s0"][g], ze["veh_v0"][g], off[g], off[g + 1], 1)
    for i in range(len(ze["vis_k"])):
        k = ze["vis_k"][i]
        if k < 0:
            continue
        g = ze["vis_veh"][i]
        if ze["vis_c_in"][i] == 0:
            add(ze["vis_t_in"][i], s_in[k], ze["vis_v_in"][i], k + 1, off[g + 1], 1)
            if ze["vis_c_out"][i] == 0:
                dw_pred.append(predict_tau(s_in[k], ze["vis_v_in"][i], s_out[k], v_fallback, v_floor))
                dw_act.append(ze["vis_t_out"][i] - ze["vis_t_in"][i])
        if ze["vis_c_out"][i] == 0:
            add(ze["vis_t_out"][i], s_out[k], ze["vis_v_out"][i], k + 1, off[g + 1], 1)
    return (np.asarray(hops), np.asarray(pred), np.asarray(act), np.asarray(dw_pred), np.asarray(dw_act))


def arrival_rates(ze, t0, t1):
    """RSU별 장기 평균 진입률(대/s), 기록 시작 진입(c_in=0)만 센다."""
    n_rsu = len(ze["rsu_xy"])
    m = (ze["vis_c_in"] == 0) & (ze["vis_t_in"] >= t0) & (ze["vis_t_in"] < t1)
    return np.bincount(ze["vis_rsu"][m], minlength=n_rsu) / (t1 - t0)


def edge_arrival_rates(ze, t0, t1):
    """토픽 구간(meta edge)별 수요 도착률(대/s): 그 구간을 경로에 둔 차량의 구역 진입 수."""
    m = (ze["vis_c_in"] == 0) & (ze["vis_t_in"] >= t0) & (ze["vis_t_in"] < t1) & (ze["vis_k"] >= 0)
    off, pe = ze["plan_edge_off"], ze["plan_edges"]
    n_e = int(ze["topic_edge"].max()) + 1 if len(ze["topic_edge"]) else 0
    cnt = np.zeros(max(n_e, int(pe.max()) + 1 if len(pe) else 0))
    for k in ze["vis_k"][m]:
        cnt[pe[off[k]:off[k + 1]]] += 1
    return cnt / (t1 - t0)


class ArrivalPredictor:
    def __init__(self, arr_q, dwell_q, v_fallback, v_floor, lam_r, info=None, lam_edge=None):
        self.arr_q = np.asarray(arr_q)        # [bucket, level]
        self.dwell_q = np.asarray(dwell_q)    # [level]
        self.v_fallback = float(v_fallback)
        self.v_floor = float(v_floor)
        self.lam_r = np.asarray(lam_r)
        self.lam_edge = np.zeros(0) if lam_edge is None else np.asarray(lam_edge)
        self.info = info or {}

    # [F1] fit seed 구역 사건에서 오차 분포를 추정해 저장한다
    @classmethod
    def fit_error(cls, zone_events, v_floor, n_buckets, t0, t1, out_path=None):
        v_all = np.concatenate([z["vis_v_in"] for z in zone_events])
        v_all = v_all[np.isfinite(v_all)]
        v_fallback = float(np.median(v_all)) if len(v_all) else v_floor
        H, P, A, DP, DA = [], [], [], [], []
        for z in zone_events:
            h, p, a, dp, da = _decision_samples(z, v_fallback, v_floor, n_buckets)
            H.append(h); P.append(p); A.append(a); DP.append(dp); DA.append(da)
        H, P, A = np.concatenate(H), np.concatenate(P), np.concatenate(A)
        DP, DA = np.concatenate(DP), np.concatenate(DA)
        err = A / P - 1.0
        arr_q = np.zeros((n_buckets, len(LEVELS)))
        counts = []
        for b in range(n_buckets):
            e = err[H == b + 1]
            counts.append(int(len(e)))
            if len(e) < 30:   # 표본이 적으면 이전 묶음을 쓴다
                arr_q[b] = arr_q[b - 1] if b > 0 else np.quantile(err, LEVELS) if len(err) else 0.0
            else:
                arr_q[b] = np.quantile(e, LEVELS)
        m = DP > 1e-3
        derr = DA[m] / DP[m] - 1.0
        dwell_q = np.quantile(derr, LEVELS) if len(derr) else np.zeros(len(LEVELS))
        lam_r = np.mean([arrival_rates(z, t0, t1) for z in zone_events], axis=0)
        lam_edge = np.mean([edge_arrival_rates(z, t0, t1) for z in zone_events], axis=0)
        info = {"n_arr": counts, "n_dwell": int(len(derr)), "v_fallback": v_fallback,
                "arr_median_err": [float(np.interp(0.5, LEVELS, q)) for q in arr_q],
                "dwell_median_err": float(np.interp(0.5, LEVELS, dwell_q))}
        pred = cls(arr_q, dwell_q, v_fallback, v_floor, lam_r, info, lam_edge)
        if out_path is not None:
            pred.save(out_path)
        return pred

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, arr_q=self.arr_q, dwell_q=self.dwell_q, v_fallback=self.v_fallback,
                     v_floor=self.v_floor, lam_r=self.lam_r, lam_edge=self.lam_edge,
                     info=np.array(json.dumps(self.info)))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(z["arr_q"], z["dwell_q"], float(z["v_fallback"]), float(z["v_floor"]),
                       z["lam_r"], json.loads(str(z["info"])), z["lam_edge"] if "lam_edge" in z.files else None)

    def err_quantile(self, level, hop):
        b = min(max(hop, 1), self.arr_q.shape[0]) - 1
        return float(np.interp(level, LEVELS, self.arr_q[b]))

    def dwell_quantile(self, level):
        return float(np.interp(level, LEVELS, self.dwell_q))

    # [F2] 도착 예측: 평균(점 예측)과 분위수 함수
    def predict(self, t, s_now, v_now, s_entry, hop):
        tau = predict_tau(s_now, v_now, s_entry, self.v_fallback, self.v_floor)
        return t + tau, (lambda level: t + tau * (1.0 + self.err_quantile(level, hop)))

    # [F3] 이탈 예측: 진입 위치에서 체류 길이 / 속도, 분위수 함수
    def predict_departure(self, t_in, s_in, s_out, v_in):
        d = predict_tau(s_in, v_in, s_out, self.v_fallback, self.v_floor)
        return t_in + d, (lambda level: t_in + d * (1.0 + self.dwell_quantile(level)))


# [F4] stats.from_fit: C3 식 입력(평균 체류 D, 평균 앞당김 L(eps))을 fit seed에서 토픽별로 추정
def fit_topic_stats(zone_events, pred, eps_list, d_b, t0, t1, out_path=None, until_edge=True):
    """meta edge(토픽 구간)와 RSU(zone 토픽)별 평균 체류 D_bar와 eps별 평균 앞당김 L_bar.

    앞당김 L = 실제 도착 - max(C1 시작 s*, 마지막 예측 시각), s* = t + tau(1 + Q_h(eps)) - 2 d_b.
    마지막 예측 시각은 도착 전 마지막 예측 시점(경로 확인 또는 직전 구역 이탈)이다. 늦으면 L = 0.
    """
    eps_list = list(eps_list)
    n_e = max(int(z["topic_edge"].max()) + 1 for z in zone_events)
    n_r = len(zone_events[0]["rsu_xy"])
    sums = {"De": np.zeros(n_e), "Dn_e": np.zeros(n_e), "Dr": np.zeros(n_r), "Dn_r": np.zeros(n_r),
            "Le": np.zeros((n_e, len(eps_list))), "Ln_e": np.zeros(n_e),
            "Lr": np.zeros((n_r, len(eps_list))), "Ln_r": np.zeros(n_r)}
    errs = []                                     # 절대 도착 오차 e = 실제 - 예측(마지막 예측 시점)
    leads = []                                    # 경로 보고(차량 등장)부터 구역 진입까지 시간(기록 중 출발 차량)
    for ze in zone_events:
        off, pe, pr = ze["plan_edge_off"], ze["plan_edges"], ze["plan_rsu"]
        s_in, s_out = ze["plan_s_in"], ze["plan_s_out"]
        voff = ze["veh_plan_off"]
        last_exit = {}
        order = np.argsort(ze["vis_t_in"], kind="stable")
        for i in order:
            k = int(ze["vis_k"][i])
            g = int(ze["vis_veh"][i])
            if k < 0:
                continue
            t_in, t_out = ze["vis_t_in"][i], ze["vis_t_out"][i]
            edges = pe[off[k]:off[k + 1]]
            r = int(pr[k])
            ok_window = t0 <= t_in < t1
            if ok_window and ze["vis_c_in"][i] == 0 and ze["vis_c_out"][i] == 0:
                # demand.until = edge_exit: 들어오는 구간은 노드 통과까지, 나가는 구간은 구역 이탈까지
                roles = ze["plan_edge_role"][off[k]:off[k + 1]] if until_edge else np.ones(len(edges))
                dur = np.where(roles == 0, ze["vis_t_node"][i] - t_in, t_out - t_in)
                sums["De"][edges] += dur
                sums["Dn_e"][edges] += 1
                sums["Dr"][r] += t_out - t_in
                sums["Dn_r"][r] += 1
            if ok_window and ze["vis_c_in"][i] == 0:
                prev = last_exit.get(g)
                if prev is not None and prev[0] <= t_in:
                    t, s, v, h = prev[0], prev[1], prev[2], k - prev[3]
                else:
                    t, s, v, h = ze["veh_t_known"][g], ze["veh_s0"][g], ze["veh_v0"][g], k - voff[g] + 1
                tau = predict_tau(s, v, s_in[k], pred.v_fallback, pred.v_floor)
                errs.append(t_in - (t + tau))
                if ze["veh_t_known"][g] > 0:
                    leads.append(t_in - ze["veh_t_known"][g])
                L = np.array([max(0.0, t_in - max(t + tau * (1.0 + pred.err_quantile(e, h)) - 2.0 * d_b, t))
                              for e in eps_list])
                sums["Le"][edges] += L
                sums["Ln_e"][edges] += 1
                sums["Lr"][r] += L
                sums["Ln_r"][r] += 1
            if ze["vis_c_out"][i] == 0:
                last_exit[g] = (t_out, s_out[k], ze["vis_v_out"][i], k)

    def mean(a, n, fallback):
        out = np.array(fallback * np.ones_like(a), dtype=float)
        nz = n > 0
        out[nz] = (a[nz].T / n[nz]).T if a.ndim > 1 else a[nz] / n[nz]
        return out

    D_all = sums["De"].sum() / max(sums["Dn_e"].sum(), 1)
    L_all = sums["Le"].sum(0) / max(sums["Ln_e"].sum(), 1)
    st = {"eps": np.array(eps_list), "D_edge": mean(sums["De"], sums["Dn_e"], D_all),
          "D_rsu": mean(sums["Dr"], sums["Dn_r"], D_all),
          "L_edge": mean(sums["Le"], sums["Ln_e"], 1.0),
          "L_rsu": mean(sums["Lr"], sums["Ln_r"], 1.0),
          "D_all": np.array(D_all), "L_all": L_all, "n_edge": sums["Dn_e"], "n_rsu": sums["Dn_r"]}
    e = np.asarray(errs)
    st["err_abs_q"] = np.quantile(e, LEVELS) if len(e) else np.zeros(len(LEVELS))   # 절대 오차 분위수(s)
    st["err_mean"] = np.array(e.mean() if len(e) else 0.0)
    st["err_sigma"] = np.array(e.std() if len(e) else 0.0)
    st["lead_q"] = np.sort(np.asarray(leads)) if leads else np.zeros(0)
    st["L_edge"][sums["Ln_e"] == 0] = L_all
    st["L_rsu"][sums["Ln_r"] == 0] = L_all
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **st)
        os.replace(tmp, out_path)
    return st


def load_topic_stats(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}