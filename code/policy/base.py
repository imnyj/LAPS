"""L0 policy/base.py: 정책 인터페이스.

엔진은 사건을 처리하고 정책에 결정할 시점만 알린다. 정책은 결정 목록을 돌려준다.
결정 형식(tid = RSU 안 토픽 번호):
  ("claim", rsu, tid, layer, vid, ts, te)   구독 요구: ts부터 이탈 감지까지(end.rule=detect), te = 도착 기한
  ("unclaim", rsu, tid, layer, vid)
  ("pull_at", rsu, tid, layer, t, t_hat)    도착 전 prefetch 예약(C3-b), t_hat = 예측 도착
on_enter는 (계층별 진입 모드, 결정 목록)을 돌려준다. 모드: fresh(E2/E3), any(사본 그대로, pull 없음),
any_or_pull(사본 있으면 그대로, 없으면 pull), pull(무조건 pull). 방문의 모든 수요 토픽에 같은 모드를 쓴다.
on_expiry는 구독하지 않은 토픽의 보유 판이 한도에 닿았을 때 "pull", "skip"(이번엔 사본), None(무시).
"""


class Policy:
    name = "Base"
    tunable = False          # eps마다 조절 변수가 있는가
    needs_prediction = False
    sends_route = False

    def __init__(self, cfg, layers, eps=None, knob=None, predictor=None, rng=None):
        self.cfg, self.layers = cfg, layers
        self.eps, self.knob = eps, knob
        self.predictor, self.rng = predictor, rng
        self.nL = len(layers)

    @staticmethod
    def decisions(*items):
        return list(items)

    def setup(self, eng):
        return []

    def on_route_known(self, veh, t, eng):
        return []

    def on_prediction_update(self, veh, t, preds, eng):
        return []

    def on_enter(self, veh, vi, rsu, t, eng):
        return ["fresh"] * self.nL, []

    def on_leave(self, veh, vi, rsu, t, eng):
        return []

    def report(self):
        """요약에 더할 정책 지표(없으면 빈 dict)."""
        return {}

    def on_expiry(self, rsu, tid, layer, t, eng):
        """pull.refresh=on_expiry: 구역 안에서 다시 요청한다(Q3)."""
        return "pull"
