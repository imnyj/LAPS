"""L0 ldm/publisher.py: 토픽별 발행 시각(판 번호 = 배열 첨자, 생성 시각 = 값).

토픽 = (RSU, 구역 안 토픽 번호, 계층). 발행 시각은 (seed, RSU, 토픽, 계층)으로 정해지는 난수열이라
방안이 달라도 같다(공통 난수). 모든 토픽은 기록 시작(t=0) 전에 판 하나를 갖는다.
period 0(T1)은 t=0에 만든 판 하나뿐이다. 배열은 처음 쓸 때 만든다.
publish = cam(LP1-07): 토픽 구간 edge의 초당 CAM 발생률 R(e, s)(tools/build_t4cam.py)로 0.1 s 눈금마다
위상 phi += 0.1 R을 더하고, phi가 정수를 넘을 때 판을 낸다(눈금당 최대 1판 = 최소 간격 0.1 s).
초기 위상은 (seed, edge) 난수이고, t=0 직전(-0.1 s)에 판 하나를 둔다. 같은 edge는 RSU가 달라도 같은 시각이다.
"""
import numpy as np


class Publisher:
    def __init__(self, layers, seed, t_end, jitter_frac, cam=None, topic_edges=None):
        self.layers = layers
        self.t_end = float(t_end)
        self.jitter = float(jitter_frac)
        self.seed = int(seed)
        self._cache = {}
        self.cam = cam                    # R(e, s) 배열(publish = cam 계층에만 쓴다)
        self.topic_edges = topic_edges    # RSU별 tid -> meta edge

    def times(self, zone, tid, layer_idx):
        key = (zone, tid, layer_idx)
        arr = self._cache.get(key)
        if arr is None:
            arr = self._cache[key] = self.schedule(zone, tid, layer_idx)
        return arr

    # [B1] 한 토픽의 발행 시각 배열을 만든다
    def schedule(self, zone, tid, layer_idx):
        L = self.layers[layer_idx]
        if L.rate <= 0:
            return np.array([0.0])
        rng = np.random.default_rng([self.seed, zone, tid, layer_idx, 20261109])
        T = L.period_s
        horizon = self.t_end + 2 * T
        if L.publish == "cam":
            return self.cam_schedule(int(self.topic_edges[zone][tid]), horizon)
        if L.publish == "poisson":
            first = -rng.exponential(T)                     # 무기억성: t=0 이전 마지막 발행
            n = int(horizon / T * 1.5) + 50
            gaps = rng.exponential(T, n)
            while gaps.sum() < horizon - first:
                gaps = np.concatenate([gaps, rng.exponential(T, n)])
            t = first + np.concatenate([[0.0], np.cumsum(gaps)])
        else:                                               # periodic_jitter
            first = -rng.uniform(0.0, T)
            n = int(horizon / (T * (1 - self.jitter))) + 2
            gaps = T * (1.0 + rng.uniform(-self.jitter, self.jitter, n))
            t = first + np.concatenate([[0.0], np.cumsum(gaps)])
        return t[t <= horizon]

    # [B1c] CAM 발행: edge e의 발생률로 0.1 s 눈금 위상 누적
    def cam_schedule(self, e, horizon):
        if self.cam is None:
            raise ValueError("publish = cam인데 CAM 발생률(data/t4cam)이 없다")
        R = self.cam[e]
        n = int(np.ceil(horizon / 0.1))
        k = np.arange(n)
        sec = np.minimum((k * 0.1 + 1e-9).astype(np.int64), len(R) - 1)
        rng = np.random.default_rng([self.seed, e, 20261120])
        cum = rng.uniform(0.0, 1.0) + np.cumsum(0.1 * R[sec])
        hit = np.floor(cum[1:]) > np.floor(cum[:-1])
        t = (k[1:][hit] * 0.1)
        return np.concatenate([[-0.1], t])

    # [B2] 시각 t까지의 최신 판(첨자, 생성 시각)
    def latest(self, zone, tid, layer_idx, t):
        arr = self.times(zone, tid, layer_idx)
        i = int(np.searchsorted(arr, t, side="right")) - 1
        return i, (arr[i] if i >= 0 else -np.inf)

    # [B3] 시각 t 뒤 첫 판(첨자, 생성 시각)
    def next_version(self, zone, tid, layer_idx, t):
        arr = self.times(zone, tid, layer_idx)
        i = int(np.searchsorted(arr, t, side="right"))
        return i, (arr[i] if i < len(arr) else np.inf)
