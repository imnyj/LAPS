"""L0 net/vehicle.py: 차량. 경로 계획, 현재 방문, 계층별 첫 수신 시각.

계층별 보유 판은 RSU 사본 시간표(net/rsu.py forward)와 첫 수신 시각으로 정해지므로
차량은 첫 수신 시각만 엔진의 tf 배열에 둔다. 보유 AoI 계산은 metrics.py만 한다.
"""
import math


class Vehicle:
    __slots__ = ("g", "vid", "t_known", "s0", "v0", "j0", "j1", "visits", "current", "eng")

    def __init__(self, g, vid, t_known, s0, v0, j0, j1, eng):
        self.g, self.vid = g, int(vid)
        self.t_known, self.s0, self.v0 = float(t_known), float(s0), float(v0)
        self.j0, self.j1 = int(j0), int(j1)      # 경로상 RSU 계획 첨자 범위 [j0, j1)
        self.visits = []                          # 실제 방문 번호(시각 순)
        self.current = None
        self.eng = eng

    def plan(self, start=None):
        """남은 계획 [(첨자 j, rsu, s_in, s_out)]."""
        e = self.eng
        a = self.j0 if start is None else start
        return [(j, int(e.plan_rsu[j]), float(e.plan_s_in[j]), float(e.plan_s_out[j])) for j in range(a, self.j1)]

    def enter(self, vi):
        self.current = vi

    def leave(self, vi):
        if self.current == vi:
            self.current = None

    def receive(self, vi, layer, t):
        """첫 수신 시각을 기록한다(이미 받았으면 더 이른 값 유지)."""
        tf = self.eng.tf
        if t < tf[vi, layer]:
            tf[vi, layer] = t

    @staticmethod
    def held_age(t, gen):
        return t - gen if gen > -math.inf else math.inf
