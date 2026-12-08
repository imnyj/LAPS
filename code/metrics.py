"""L0 metrics.py: 지표 계산과 요약. AoI 정의는 이곳에만 둔다.

차량 보유 AoI(t) = t - (차량이 가진 판의 생성 시각).
위반(viol.def):
  aos = 판이 없거나, AoI > A_max이고 더 새 판이 이미 생성된 시간(Age of Synchronization 계열, Q2)
  aoi = 판이 없거나 AoI > A_max인 시간(이전 정의)
위반율(계층별) = 수요 체류 시간 중 위반 시간 / 수요 체류 시간(U3). 수요 = (차량 방문, 토픽).
원천 하한(floor_*)은 aoi 정의로 서버 최신 판을 바로 받는다고 둔 진단값이다.
집계 창은 [warmup_s, sim_s)이다.
"""
import math

import numpy as np

from net.messages import SIGNAL_KINDS


def _F(x, y, g):
    """생성 시각 g인 판을 [x, y] 동안 가질 때 AoI 적분."""
    return ((y - g) ** 2 - (x - g) ** 2) / 2.0


def _V(x, y, th):
    """[x, y] 중 위반 시작 시각 th 이후의 시간."""
    with np.errstate(invalid="ignore"):
        return np.maximum(0.0, y - np.maximum(x, th))


def age_integrals(tl_t, tl_g, a, b, tf, A, tl_next=None):
    """방문별 [a, b] 구간의 (위반 시간, AoI 적분, 판 보유 시간).

    tl_t, tl_g: 차량 쪽 판 시간표(바뀌는 시각 오름차순, 그때부터의 생성 시각, 비감소).
    tf: 첫 수신 시각(그 전은 판 없음 = 위반). 판은 tf부터 시간표를 따른다.
    tl_next: 구간 판 다음 판의 생성 시각(aos 정의). 주면 위반 시작 = max(g + A, 다음 판 생성).
    """
    a, b, tf = (np.asarray(v, dtype=np.float64) for v in (a, b, tf))
    if len(tl_t) == 0:
        dur = np.maximum(b - a, 0.0)
        return dur, np.zeros_like(a), np.zeros_like(a)
    tl_t = np.asarray(tl_t, np.float64)
    tl_g = np.asarray(tl_g, np.float64)
    with np.errstate(invalid="ignore"):
        th = tl_g + A
    if tl_next is not None:
        th = np.maximum(th, np.asarray(tl_next, np.float64))
    c = np.minimum(np.maximum(np.maximum(tf, a), tl_t[0]), np.maximum(b, a))
    pre = c - a
    seg_end = np.append(tl_t[1:], np.inf)
    fin = np.isfinite(seg_end)
    full_int = np.where(fin, _F(tl_t, np.where(fin, seg_end, 0.0), tl_g), 0.0)
    full_vio = np.where(fin, _V(tl_t, np.where(fin, seg_end, 0.0), th), 0.0)
    P_int = np.concatenate([[0.0], np.cumsum(full_int)])
    P_vio = np.concatenate([[0.0], np.cumsum(full_vio)])
    i0 = np.searchsorted(tl_t, c, side="right") - 1
    i1 = np.searchsorted(tl_t, b, side="right") - 1
    i0 = np.clip(i0, 0, len(tl_t) - 1)
    i1 = np.clip(i1, 0, len(tl_t) - 1)
    has = b > c
    same = i1 <= i0
    g0, g1 = tl_g[i0], tl_g[i1]
    e0 = np.where(same, b, seg_end[i0])
    e0 = np.where(np.isfinite(e0), e0, b)
    integ = _F(c, e0, g0)
    vio = _V(c, e0, th[i0])
    mid_int = P_int[i1] - P_int[np.minimum(i0 + 1, i1)]
    mid_vio = P_vio[i1] - P_vio[np.minimum(i0 + 1, i1)]
    integ = integ + np.where(same, 0.0, mid_int + _F(tl_t[i1], b, g1))
    vio = vio + np.where(same, 0.0, mid_vio + _V(tl_t[i1], b, th[i1]))
    integ = np.where(has, integ, 0.0)
    vio = np.where(has, vio, 0.0)
    return pre + vio, integ, np.where(has, b - c, 0.0)


class MetricBook:
    def __init__(self, layers, t0, t1):
        self.layers = layers
        self.t0, self.t1 = float(t0), float(t1)
        nL = len(layers)
        self.bh_bytes = np.zeros(nL)
        self.radio_bytes = np.zeros(nL)   # G7/LP1-08: RSU->차량 무선 전달 바이트(engine.finalize, 결과에 영향 없음)
        self.bh_msgs = np.zeros(nL, np.int64)
        self.sig_msgs = {k: 0 for k in SIGNAL_KINDS}
        self.sig_bytes = {k: 0 for k in SIGNAL_KINDS}
        self.dwell = np.zeros(nL)
        self.viol = np.zeros(nL)
        self.age_int = np.zeros(nL)
        self.data_time = np.zeros(nL)
        self.floor_viol = np.zeros(nL)
        self.first_delay = [[] for _ in range(nL)]
        self.n_noreceive = np.zeros(nL, np.int64)
        self.n_late = np.zeros(nL, np.int64)
        self.pull_req = np.zeros(nL, np.int64)     # 계층별 PullReq(측정 pull 간격 대조용)
        self.n_first = np.zeros(nL, np.int64)

    def in_window(self, t):
        return self.t0 <= t < self.t1

    def count_in_window(self, times):
        times = np.asarray(times)
        return int(((times >= self.t0) & (times < self.t1)).sum())

    def on_backhaul(self, t, layer, nbytes, count=1):
        if self.in_window(t):
            self.bh_bytes[layer] += nbytes
            self.bh_msgs[layer] += count

    def on_signal(self, t, kind, nbytes, count=1, layer=None):
        if self.in_window(t):
            self.sig_msgs[kind] += count
            self.sig_bytes[kind] += nbytes
            if kind == "PullReq" and layer is not None:
                self.pull_req[layer] += count

    # [M1] 판 시간표로 방문별 AoI 톱니를 적분해 위반 시간과 평균 AoI를 더한다
    def on_age_segment(self, layer, tl_t, tl_g, t_in, t_out, tf, floor_tl=None, tl_next=None):
        a = np.maximum(np.asarray(t_in, np.float64), self.t0)
        b = np.minimum(np.asarray(t_out, np.float64), self.t1)
        keep = b > a
        a, b, tf = a[keep], b[keep], np.asarray(tf, np.float64)[keep]
        A = self.layers[layer].a_max
        vio, integ, dt = age_integrals(tl_t, tl_g, a, b, tf, A, tl_next)
        # [M2] 계층별로 더한다(차량별 값은 방문 단위로 이미 합산됨)
        self.dwell[layer] += float((b - a).sum())
        self.viol[layer] += float(vio.sum())
        self.age_int[layer] += float(integ.sum())
        self.data_time[layer] += float(dt.sum())
        if floor_tl is not None:
            fv, _, _ = age_integrals(floor_tl[0], floor_tl[1], a, b, a, A)
            self.floor_viol[layer] += float(fv.sum())

    def on_first_receive(self, layer, t_in, t_out, tf, radio=0.0, fresh_at_entry=None, exempt=None):
        """창 안에서 시작한 실제 진입 수요의 첫 수신 지연. 이탈 전 못 받으면 미수신으로 센다.
        늦은 첫 수신(eps.meaning = first_receive_late, late.basis = a_max): 진입 순간 AoI <= A_max인 판을
        받지 못함 = 첫 수신 > 진입 + 무선 지연, 또는 진입 때 받은 판의 진입 순간 AoI > A_max."""
        t_in, t_out, tf = (np.asarray(v, np.float64) for v in (t_in, t_out, tf))
        m = (t_in >= self.t0) & (t_in < self.t1)
        got = m & (tf < t_out)
        ok = tf <= t_in + radio + 1e-6
        if fresh_at_entry is not None:
            ok &= np.asarray(fresh_at_entry, bool)
        if exempt is not None:   # 서버에도 신선한 판이 없던 진입(engine 서버 하한)은 늦음에서 뺀다
            ok |= np.asarray(exempt, bool)
        self.n_late[layer] += int((m & ~ok).sum())
        self.n_first[layer] += int(m.sum())
        self.first_delay[layer].extend((tf[got] - t_in[got]).tolist())
        self.n_noreceive[layer] += int((m & ~got).sum())

    def summary(self):
        out = {}
        fin = []
        for li, L in enumerate(self.layers):
            n = L.name
            out[f"bh_bytes_{n}"] = float(self.bh_bytes[li])
            out[f"bh_msgs_{n}"] = int(self.bh_msgs[li])
            out[f"radio_bytes_{n}"] = float(self.radio_bytes[li])
            vr = self.viol[li] / self.dwell[li] if self.dwell[li] > 0 else math.nan
            out[f"viol_{n}"] = vr
            out[f"floor_{n}"] = self.floor_viol[li] / self.dwell[li] if self.dwell[li] > 0 else math.nan
            out[f"aoi_{n}"] = (self.age_int[li] / self.data_time[li]
                               if L.finite and self.data_time[li] > 0 else math.nan)
            fd = self.first_delay[li]
            out[f"first_ms_{n}"] = 1000.0 * float(np.mean(fd)) if fd else math.nan
            out[f"first_p95_ms_{n}"] = 1000.0 * float(np.percentile(fd, 95)) if fd else math.nan
            nv = len(fd) + int(self.n_noreceive[li])
            out[f"norecv_{n}"] = self.n_noreceive[li] / nv if nv else math.nan
            out[f"late_{n}"] = self.n_late[li] / self.n_first[li] if self.n_first[li] else math.nan
            out[f"pullreq_{n}"] = int(self.pull_req[li])
            if L.finite:
                fin.append(vr)
        out["bh_bytes"] = float(self.bh_bytes.sum())
        # T1(HD map 타일)은 RSU당 한 번이라 모든 방안에 같아 차이를 가린다. 비교용으로 T1을 뺀 합도 둔다
        out["bh_bytes_noT1"] = float(sum(self.bh_bytes[li] for li, L in enumerate(self.layers) if L.name != "T1"))
        out["viol_all"] = float(np.nanmean(fin)) if fin else math.nan
        late = [out[f"late_{L.name}"] for L in self.layers]
        out["late_all"] = float(np.nanmean(late)) if late else math.nan
        out["sig_msgs"] = int(sum(self.sig_msgs.values()))
        out["sig_bytes"] = int(sum(self.sig_bytes.values()))
        for k in SIGNAL_KINDS:
            out[f"sig_{k}"] = int(self.sig_msgs[k])
        out["dwell_s"] = float(self.dwell[0])
        return out
