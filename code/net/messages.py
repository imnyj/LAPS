"""L0 net/messages.py: 메시지 종류와 크기(EN 302 895의 Subscribe/Unsubscribe/Notify 대응).

제어 메시지는 config의 ctrl.size_B, Data는 계층 크기다.
- Subscribe: RSU -> 원 서버 대리 구독(보유 판 번호를 실어 보내고, 새 판이 있으면 Data로 답을 받음)
- Unsubscribe: 구독 해제
- PullReq: 1회 요청(보유 판 번호 포함)
- Notify: 새 판이 없을 때의 짧은 답(not modified)
- RouteReport: 차량 경로 보고(경로상 RSU마다 1건)
- PredUpdate: 예측 갱신 통지(차량이 RSU에 진입, 이탈할 때 서빙 RSU -> 경로상 남은 RSU마다 1건, LP1-03)
- Data: 계층 판 전송
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class _Ctrl:
    kind: str

    def size_bytes(self, cfg, layer=None):
        return cfg.ctrl_B


Subscribe = _Ctrl("Subscribe")
Unsubscribe = _Ctrl("Unsubscribe")
PullReq = _Ctrl("PullReq")
Notify = _Ctrl("Notify")
RouteReport = _Ctrl("RouteReport")
PredUpdate = _Ctrl("PredUpdate")


@dataclass(frozen=True)
class _Data:
    kind: str = "Data"

    def size_bytes(self, cfg, layer):
        return cfg.layers[layer]["size_B"]


Data = _Data()
SIGNAL_KINDS = ("Subscribe", "Unsubscribe", "PullReq", "Notify", "RouteReport", "PredUpdate")
