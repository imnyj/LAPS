"""L0 net/backhaul.py: 원 서버 <-> RSU 단방향 고정 지연과 바이트 집계(혼잡 모델 없음)."""


class Backhaul:
    def __init__(self, delay_s, cfg, book):
        self.delay_s = float(delay_s)
        self.cfg = cfg
        self.book = book

    def send(self, t, msg, layer=None, count=1):
        """시각 t에 msg를 count건 보낸다. 도착 시각을 돌려준다.

        Data는 백홀 갱신 바이트(계층별), 나머지는 시그널링으로 센다.
        """
        nbytes = msg.size_bytes(self.cfg, layer) * count
        if msg.kind == "Data":
            self.book.on_backhaul(t, layer, nbytes, count)
        else:
            self.book.on_signal(t, msg.kind, nbytes, count, layer)
        return t + self.delay_s

    def send_batch(self, times, msg, layer):
        """여러 시각에 보낸 같은 메시지(push 묶음, 주기 갱신)를 한 번에 센다. 집계 창 안의 건만 더한다."""
        n = self.book.count_in_window(times)
        if n:
            self.send(self.book.t0, msg, layer, n)
        return n
