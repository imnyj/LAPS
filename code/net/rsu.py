"""L0 net/rsu.py: RsuBroker. 대리 구독, 토픽별 최신 판 1개 보관, pull, 구역 내 전달.

토픽 = (구역 안 토픽 번호 tid, 계층 li). tid는 topic.unit=edge_dir이면 그 RSU 노드에 닿는 한 방향
도로 구간, zone이면 0 하나다. 판 사본은 시간표로 기록한다. 출처는 세 가지다.
- pull 또는 Subscribe 답(도착 시각, 생성 시각)
- 구독 구간 동안의 push: 원 서버 쪽 구간 [시작, 끝) 안의 발행 p가 p + d_b에 도착(발행마다 사건을
  만들지 않고 구간을 닫을 때 한꺼번에 센다. on_publish 참조)
- RSUC 주기 갱신 배열
차량(수요)은 첫 수신 뒤 RSU 사본의 바뀜을 무선 지연만큼 늦게 그대로 받는다(새 판만 전달).
pull.refresh=on_expiry이면 구독하지 않은 토픽에서 보유 판이 한도에 닿을 때 다시 요청한다(Q3).
"""
import bisect
import math

import numpy as np

from net.messages import Data, Notify, PullReq, Subscribe, Unsubscribe

INF = math.inf


class _Topic:
    __slots__ = ("pull_t", "pull_g", "intervals", "per_t", "per_g", "pending", "longpoll", "waiters",
                 "claims", "n_active", "subscribed", "exp_token", "done_at")

    def __init__(self):
        self.pull_t, self.pull_g = [], []
        self.intervals = []          # [서버 쪽 시작, 끝(None = 열림)]
        self.per_t = self.per_g = None
        self.pending = None          # 진행 중 pull(또는 Subscribe 답) 도착 시각
        self.longpoll = False        # 진행 중 pull이 새 판을 기다리는 중인가
        self.waiters = []            # (수요 번호, 진입 시각)
        self.claims = {}             # (vid, 계획 j) -> [ts, te, left, active, token, arrive_end]
        self.n_active = 0
        self.subscribed = False
        self.exp_token = 0
        self.done_at = None          # 도착 사건(PULL_DONE)을 예약한 pull 도착 시각


class RsuBroker:
    def __init__(self, rid, eng, n_topics):
        self.rid = rid
        self.eng = eng
        self.cfg = eng.cfg
        self.layers = eng.layers
        self.db = eng.backhaul.delay_s
        self.pub = eng.publisher
        self.bh = eng.backhaul
        self.n_topics = n_topics
        self.topics = {(tid, li): _Topic() for tid in range(n_topics) for li in range(len(self.layers))}
        self.present = [dict() for _ in range(n_topics)]     # tid -> {vid: 수요 번호}
        self._pl = {}

    def pubs(self, tid, li):
        return self.pub.times(self.rid, tid, li)

    def plist(self, tid, li):
        """발행 시각의 파이썬 목록(스칼라 이분 탐색이 numpy보다 빨라 사건 처리에 쓴다)."""
        pl = self._pl.get((tid, li))
        if pl is None:
            pl = self._pl[tid, li] = self.pubs(tid, li).tolist()
        return pl

    # ---------- 사본 조회 ----------
    def copy_gen(self, tid, li, t):
        """시각 t에 RSU가 가진 판의 생성 시각(없으면 -inf)."""
        tp = self.topics[tid, li]
        g = -INF
        pt = tp.pull_t
        if pt:
            if pt[-1] <= t:
                g = tp.pull_g[-1]
            else:
                i = bisect.bisect_right(pt, t) - 1
                if i >= 0:
                    g = tp.pull_g[i]
        if tp.intervals:
            pubs = self.plist(tid, li)
            for s, e in reversed(tp.intervals):
                hi = t - self.db
                if hi < s:
                    continue
                j = bisect.bisect_right(pubs, hi) - 1
                if e is not None:
                    j = min(j, bisect.bisect_left(pubs, e) - 1)
                if j >= 0 and pubs[j] >= s:
                    g = max(g, pubs[j])
                    break
        if tp.per_t is not None:
            k = int(np.searchsorted(tp.per_t, t, side="right")) - 1
            if k >= 0:
                g = max(g, tp.per_g[k])
        return g

    def first_change_after(self, tid, li, t, until):
        """t 뒤 until까지 RSU 사본이 더 새 판으로 바뀌는 첫 시각(없으면 None)."""
        tp = self.topics[tid, li]
        g0 = self.copy_gen(tid, li, t)
        best = INF
        i = bisect.bisect_right(tp.pull_t, t)
        while i < len(tp.pull_t) and tp.pull_t[i] <= until:
            if tp.pull_g[i] > g0:
                best = tp.pull_t[i]
                break
            i += 1
        pubs = self.pubs(tid, li)
        for s, e in tp.intervals:
            lo = max(s, t - self.db, g0)
            j = int(np.searchsorted(pubs, lo, side="right"))
            if j < len(pubs) and pubs[j] >= s and (e is None or pubs[j] < e):
                best = min(best, pubs[j] + self.db)
        if tp.per_t is not None:
            k = int(np.searchsorted(tp.per_t, t, side="right"))
            while k < len(tp.per_t) and tp.per_t[k] <= until:
                if tp.per_g[k] > g0:
                    best = min(best, tp.per_t[k])
                    break
                k += 1
        return best if best <= until else None

    # ---------- 구독 ----------
    def subscribe(self, tid, li, t):
        """대리 구독 시작: Subscribe(보유 판 번호 포함), 새 판이 있으면 Data 답."""
        tp = self.topics[tid, li]
        tp.subscribed = True
        ts = self.bh.send(t, Subscribe, li)
        tp.intervals.append([ts, None])
        self._reply(tid, li, t, ts, longpoll=False)

    def unsubscribe(self, tid, li, t):
        tp = self.topics[tid, li]
        tp.subscribed = False
        ts = self.bh.send(t, Unsubscribe, li)
        tp.intervals[-1][1] = ts
        self.on_publish(tid, li, tp.intervals[-1])
        self.arm_expiry(tid, li, t)

    def on_publish(self, tid, li, interval):
        """[P1] 구독 구간 밖 발행은 백홀을 쓰지 않는다. [P2] 구간 안 발행은 Data로 센다.
        [P3] 구역 안 차량 전달은 사본 시간표를 통해 metrics에서 처리한다."""
        s, e = interval
        pubs = self.pubs(tid, li)
        a = int(np.searchsorted(pubs, s, side="left"))
        b = int(np.searchsorted(pubs, e, side="left"))
        self.bh.send_batch(pubs[a:b], Data, li)

    def _reply(self, tid, li, t, ts, longpoll):
        """서버가 ts에 최신 판을 확인한다. RSU 보유 판보다 새로우면 Data로 답한다.
        아니면 longpoll이면 다음 판이 생기는 즉시 Data로, 아니면 Notify로 답한다."""
        tp = self.topics[tid, li]
        pl = self.plist(tid, li)
        j = bisect.bisect_right(pl, ts)
        gen = pl[j - 1] if j > 0 else -INF                  # 서버 최신 판(Publisher.latest와 같음)
        held = self.copy_gen(tid, li, t)
        send = ts
        if gen <= held and longpoll:
            gen = pl[j] if j < len(pl) else INF              # 다음 판(Publisher.next_version과 같음)
            send = gen
            tp.longpoll = True
        if gen > held and math.isfinite(send):
            self.bh.send(send, Data, li)
            arr = send + self.db
            # 걸어 둔 요청(T2 until_new)은 먼 미래에 도착하므로 도착 시각 순서를 지켜 끼워 넣는다
            k = bisect.bisect_right(tp.pull_t, arr)
            tp.pull_t.insert(k, arr)
            tp.pull_g.insert(k, gen)
        else:
            self.bh.send(ts, Notify, li)
            arr = ts + self.db                    # 걸어 둔 요청이 있으면 그 표시는 그대로 둔다
        tp.pending = arr if tp.pending is None else max(tp.pending, arr)
        if not self.eng.fast_chain or tp.waiters:
            tp.done_at = arr
            self.eng.push(arr, self.eng.PULL_DONE, (self.rid, tid, li))
        else:
            # 만료 사슬 단축: 기다리는 수요가 없으면 도착 사건 없이 다음 만료 확인을 바로 예약한다.
            # 도착 뒤 사본 = max(보유 판, 받은 판). 도착 전 상태 변화는 on_expire가 다시 확인한다
            self._arm_at(tid, li, arr, max(held, gen) if math.isfinite(send) else held)

    def _arm_at(self, tid, li, t_arr, g_after):
        A = self.layers[li].a_max
        if self.eng.expiry_off or not math.isfinite(A) or g_after == -INF:
            return
        tp = self.topics[tid, li]
        tp.exp_token += 1
        self.eng.push(max(g_after + A - self.eng.lead[li], t_arr), self.eng.EXPIRE, (self.rid, tid, li, tp.exp_token))

    def _ensure_done(self, tid, li):
        """기다리는 수요가 생겼는데 진행 중 pull의 도착 사건이 없으면 만든다(만료 사슬 단축용)."""
        tp = self.topics[tid, li]
        if tp.pending is not None and tp.pending > self.eng.now and tp.done_at != tp.pending:
            tp.done_at = tp.pending
            self.eng.push(tp.pending, self.eng.PULL_DONE, (self.rid, tid, li))

    # ---------- 구독 요구(claim) ----------
    def _present(self, tid, key):
        """요구 키(vid, 계획 j)의 방문이 지금 그 토픽에 있는가(같은 차량의 다른 방문과 구별, critic R-1)."""
        d = self.present[tid].get(key[0])
        return d is not None and (key[1] is None or self.eng.dem_plan[d] == key[1])

    def _active(self, c, tid, key, t):
        """end.rule = detect: 요구는 시작 ts부터 이탈 감지까지. te는 도착 기한(그때까지 안 오면 취소)."""
        ts, te, left = c[0], c[1], c[2]
        if t < ts:
            return False
        if self._present(tid, key):
            return not c[5]          # arrive_end(12-03 변형 H): 도착하면 구독 요구를 끝내고 pull로 넘긴다
        if c[5] == 2 and self.present[tid]:
            return False             # 변형 D: 다른 차량이 있으면 그 pull 갱신이 사본을 유지하므로 구독하지 않는다
        if left:
            return False
        return te is None or t < te

    def _eval(self, tid, li, key, t):
        tp = self.topics[tid, li]
        c = tp.claims.get(key)
        if c is None:
            return
        act = self._active(c, tid, key, t)
        if act != c[3]:
            c[3] = act
            tp.n_active += 1 if act else -1
            if act and tp.n_active == 1 and not tp.subscribed:
                self.subscribe(tid, li, t)
            elif not act and tp.n_active == 0 and tp.subscribed:
                self.unsubscribe(tid, li, t)
        if (not act and not self._present(tid, key) and t >= c[0]
                and (c[2] or (c[1] is not None and t >= c[1]))):
            del tp.claims[key]

    def _eval_d(self, tid, t):
        """변형 D: 토픽의 차량 유무가 바뀌면 D 요구(arrive_end == 2)를 다시 판정한다."""
        for li in range(len(self.layers)):
            tp = self.topics[tid, li]
            for k in [k for k, c in tp.claims.items() if c[5] == 2]:
                self._eval(tid, li, k, t)

    def set_claim(self, tid, li, key, ts, te, t, arrive_end=0):
        """vid의 구독 요구를 두거나 바꾼다. ts부터 이탈 감지까지, te는 도착 기한(None = 기한 없음).
        확인할 시각과 토큰을 돌려준다."""
        tp = self.topics[tid, li]
        old = tp.claims.get(key)
        token = (old[4] + 1) if old else 0
        if old is not None and old[3]:          # 이미 시작한 예약은 시작 시각을 당기거나 늦추지 않는다(c3 4절)
            ts = old[0]
        tp.claims[key] = [ts, te, old[2] if old else False, old[3] if old else False, token, int(arrive_end)]
        self._eval(tid, li, key, t)
        return [x for x in (ts, te) if x is not None and math.isfinite(x) and x > t], token

    def drop_claim(self, tid, li, key, t):
        tp = self.topics[tid, li]
        c = tp.claims.get(key)
        if c is None:
            return
        if c[3]:
            c[3] = False
            tp.n_active -= 1
            if tp.n_active == 0 and tp.subscribed:
                self.unsubscribe(tid, li, t)
        del tp.claims[key]

    def check_claim(self, tid, li, key, token, t):
        c = self.topics[tid, li].claims.get(key)
        if c is not None and c[4] == token:
            self._eval(tid, li, key, t)

    # ---------- pull ----------
    def pull(self, tid, li, t, longpoll=False):
        """[E4] 진행 중 pull이 있으면 새로 보내지 않는다."""
        tp = self.topics[tid, li]
        if tp.pending is not None and tp.pending > t:
            return tp.pending      # 도착 시각과 같으면 이미 도착한 것으로 본다(PULL_DONE이 같은 시각 사건보다 먼저)
        ts = self.bh.send(t, PullReq, li)
        self._reply(tid, li, t, ts, longpoll)
        return tp.pending

    def on_pull_done(self, tid, li, t):
        """pull 답 도착: 기다리던 수요에 전달(그 사이 push로 더 일찍 바뀌었으면 그 시각)."""
        tp = self.topics[tid, li]
        if tp.pending is not None and tp.pending <= t:
            tp.pending = None
            tp.longpoll = False
        if tp.waiters:
            rd = self.eng.radio[li]
            keep = []
            for d, te in tp.waiters:
                vid = self.eng.dem_vid[d]
                if self.present[tid].get(vid) != d or self.eng.tf[d, li] < INF:
                    continue
                ch = self.first_change_after(tid, li, te, t)
                if ch is None:
                    if self.copy_gen(tid, li, t) == -INF:
                        keep.append((d, te))
                        continue
                    ch = t
                self.eng.tf[d, li] = ch + rd
            tp.waiters = keep
        self.arm_expiry(tid, li, t)

    def arm_expiry(self, tid, li, t):
        """[X1] 구독하지 않은 토픽에 수요가 있으면, 사본(=차량 보유 판)이 한도에 닿는 시각에 확인을 예약한다."""
        if self.eng.expiry_off:
            return
        tp = self.topics[tid, li]
        A = self.layers[li].a_max
        if tp.subscribed or not self.present[tid] or not math.isfinite(A):
            return
        g = self.copy_gen(tid, li, t)
        if g == -INF:
            return
        tp.exp_token += 1
        # pull.lead: 백홀 왕복 + 무선 처리만큼 먼저 요청해 새 판이 한도 전에 닿게 한다
        self.eng.push(max(g + A - self.eng.lead[li], t), self.eng.EXPIRE, (self.rid, tid, li, tp.exp_token))

    def on_expire(self, tid, li, token, t):
        """[X2] 보유 판이 한도에 닿음: 정책이 정한 대로 다시 요청(새 판이 없으면 생길 때까지 기다림)."""
        tp = self.topics[tid, li]
        if token != tp.exp_token or tp.subscribed or not self.present[tid]:
            return
        A = self.layers[li].a_max
        g = self.copy_gen(tid, li, t)
        if t - g < A - self.eng.lead[li] - 1e-9:  # 그 사이 더 새 판을 받았다
            return self.arm_expiry(tid, li, t)
        if tp.pending is not None and tp.pending > t:
            # 진행 중 pull에 합침(정책 판정 없이). 완료 때 다시 확인한다.
            # 같은 시각(pending == t)이면 도착한 것으로 보고 합치지 않는다(같은 시각 무한 재예약 방지)
            if self.eng.fast_chain and tp.done_at != tp.pending:
                tp.exp_token += 1
                self.eng.push(tp.pending, self.eng.EXPIRE, (self.rid, tid, li, tp.exp_token))
            return
        act = self.eng.policy.on_expiry(self.rid, tid, li, t, self.eng)
        if act == "pull":
            # T2.pull_hold = until_new: 포아송 계층은 새 판이 생길 때까지 서버에 요청을 걸어 둔다.
            # 주기 계층은 새 판이 없으면 Notify를 받고 다음 왕복에 다시 묻는다
            self.pull(tid, li, t, longpoll=self.eng.hold[li])
        elif act == "skip":                       # 이번 요청은 사본으로 답함. 다음 요청은 한도 뒤
            tp.exp_token += 1
            self.eng.push(t + A, self.eng.EXPIRE, (self.rid, tid, li, tp.exp_token))

    def prefetch(self, tid, li, t, t_hat):
        """C3-b 도착 전 1회 pull(prefetch.rule): 예측 도착 t_hat에 사본이 만료 문턱(A - g)을 넘으면 받는다."""
        g = self.copy_gen(tid, li, t)
        A = self.layers[li].a_max
        if g == -INF or (t_hat - g) > A - self.eng.lead[li]:
            self.pull(tid, li, t)

    def set_periodic(self, tid, li, fetch_t):
        """RSUC 주기 갱신: fetch 시각마다 PullReq, 서버는 새 판 여부와 무관하게 Data를 보낸다."""
        tp = self.topics[tid, li]
        fetch_t = np.asarray(fetch_t, dtype=np.float64)
        self.bh.send_batch(fetch_t, PullReq, li)
        srv = fetch_t + self.db
        self.bh.send_batch(srv, Data, li)
        pubs = self.pubs(tid, li)
        j = np.searchsorted(pubs, srv, side="right") - 1
        tp.per_t = srv + self.db
        tp.per_g = np.where(j >= 0, pubs[np.maximum(j, 0)], -INF)

    # ---------- 차량 ----------
    def on_vehicle_enter(self, demands, vid, t, modes):
        """[E1] 수요 토픽, 계층마다 RSU 사본의 AoI를 본다. [E2] 한도 안이면 바로 전달.
        [E3] 없거나 낡았으면 pull. [E4] 진행 중 pull이 있으면 기다린다(새 판을 기다리는 중이면
        서버에 더 새 판이 없다는 뜻이므로 사본을 바로 준다). 모드는 정책이 정한다."""
        rd = self.eng.radio
        for d, tid in demands:
            self.present[tid][vid] = d
            key = (vid, int(self.eng.dem_plan[d]))
            for li in range(len(self.layers)):
                if key in self.topics[tid, li].claims:
                    self._eval(tid, li, key, t)
            self._eval_d(tid, t)
        for d, tid in demands:
            for li, mode in enumerate(modes):
                tp = self.topics[tid, li]
                g = self.copy_gen(tid, li, t)
                have = g > -INF
                held_open = tp.longpoll and tp.pending is not None and tp.pending > t
                if mode == "fresh" and have and ((t - g) <= self.layers[li].a_max or held_open):
                    self.eng.tf[d, li] = t + rd[li]
                elif mode in ("any", "any_or_pull") and have:
                    self.eng.tf[d, li] = t + rd[li]
                elif mode == "any":
                    ch = self.first_change_after(tid, li, t, INF)
                    if ch is not None:
                        self.eng.tf[d, li] = ch + rd[li]
                else:
                    tp.waiters.append((d, t))
                    self.pull(tid, li, t)
                    self._ensure_done(tid, li)
                self.arm_expiry(tid, li, t)

    def on_vehicle_leave(self, vid, demands, t):
        """[L1] 이탈(감지)을 구독 요구에 반영한다. [L2] 요구가 모두 끝나면 Unsubscribe.
        감지 지연 중 같은 차량이 다시 들어왔으면(다른 수요 번호) 그대로 둔다."""
        for d, tid in demands:
            if self.present[tid].get(vid) != d:
                continue
            del self.present[tid][vid]
            key = (vid, int(self.eng.dem_plan[d]))
            for li in range(len(self.layers)):
                c = self.topics[tid, li].claims.get(key)
                if c is not None:
                    c[2] = True
                    self._eval(tid, li, key, t)
            self._eval_d(tid, t)

    def forward(self, tid, li, radio_delay):
        """차량 쪽 판 시간표 = RSU 사본 시간표를 무선 지연만큼 늦춘 것(새 판만, 생성 시각 비감소)."""
        tp = self.topics[tid, li]
        ts, gs = [np.asarray(tp.pull_t)], [np.asarray(tp.pull_g)]
        pubs = self.pubs(tid, li)
        for s, e in tp.intervals:
            a = int(np.searchsorted(pubs, s, side="left"))
            b = int(np.searchsorted(pubs, e, side="left"))
            ts.append(pubs[a:b] + self.db)
            gs.append(pubs[a:b])
        if tp.per_t is not None:
            ts.append(tp.per_t)
            gs.append(tp.per_g)
        t = np.concatenate(ts)
        g = np.concatenate(gs)
        if len(t) == 0:
            return t, g
        o = np.lexsort((g, t))
        t, g = t[o], g[o]
        gm = np.maximum.accumulate(g)
        keep = np.ones(len(t), bool)
        keep[1:] = gm[1:] > gm[:-1]
        keep &= np.isfinite(gm)
        return t[keep] + radio_delay, gm[keep]

    def close(self, t_end):
        for (tid, li), tp in self.topics.items():
            if tp.intervals and tp.intervals[-1][1] is None:
                tp.intervals[-1][1] = t_end
                self.on_publish(tid, li, tp.intervals[-1])
