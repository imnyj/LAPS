"""LP1-07: T4 CAM 발행 시험."""
import numpy as np

from ldm.layers import Layer
from ldm.publisher import Publisher


def _pub(rates):
    L = [Layer("T4", 0.1, 6000, 0.15, "cam")]
    cam = np.asarray(rates, float)[None, :]
    return Publisher(L, 7, len(rates) - 1, 0.1, cam=cam, topic_edges=[[0]])


def test_cam_rate_bounds():
    p = _pub([10.0] * 20 + [1.0] * 20 + [0.0] * 20 + [10.0] * 3)
    t = p.times(0, 0, 0)
    assert t[0] == -0.1 and np.all(np.diff(t) >= 0.1 - 1e-9)
    n_fast = ((t >= 0) & (t < 20)).sum()
    n_slow = ((t >= 20) & (t < 40)).sum()
    n_none = ((t >= 40.5) & (t < 60)).sum()
    assert 199 <= n_fast <= 200
    assert 19 <= n_slow <= 21
    assert n_none == 0


def test_cam_same_edge_same_times():
    L = [Layer("T4", 0.1, 6000, 0.15, "cam")]
    cam = np.full((2, 30), 3.0)
    p = Publisher(L, 7, 29, 0.1, cam=cam, topic_edges=[[1], [0, 1]])
    assert np.array_equal(p.times(0, 0, 0), p.times(1, 1, 0))


def test_first_receive_exempt_when_server_stale():
    """11-21: 서버에도 신선한 판이 없던 진입은 늦은 첫 수신에서 뺀다(빈 구간의 CAM 미발행)."""
    from metrics import MetricBook
    L = [Layer("T4", 0.1, 6000, 0.15, "cam")]
    b = MetricBook(L, 0.0, 100.0)
    t_in = np.array([10.0, 20.0, 30.0])
    tf = t_in + 0.026                      # 셋 다 왕복 뒤에 받음
    b.on_first_receive(0, t_in, t_in + 5, tf, 0.006, np.ones(3, bool), np.array([True, False, True]))
    assert b.n_late[0] == 1 and b.n_first[0] == 3
