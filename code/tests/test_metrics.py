"""(b) AoI 적분과 위반 시간: 손 계산 사례."""
import math

import numpy as np

from metrics import MetricBook, age_integrals


def test_age_integrals_hand():
    # 시간표: t=10부터 생성 9, t=12부터 생성 11.5. 방문 [10, 14], 첫 수신 10.5, A=1.5
    # [10,10.5] 판 없음 -> 위반 0.5
    # [10.5,12] 생성 9: AoI 1.5->3, 1.5 초과 1.5 s, 적분 (9-2.25)/2 = 3.375
    # [12,14] 생성 11.5: AoI 0.5->2.5, t>13 위반 1.0 s, 적분 (6.25-0.25)/2 = 3.0
    v, i, d = age_integrals([10.0, 12.0], [9.0, 11.5], [10.0], [14.0], [10.5], 1.5)
    assert abs(v[0] - 3.0) < 1e-12
    assert abs(i[0] - 6.375) < 1e-12
    assert abs(d[0] - 3.5) < 1e-12


def test_age_integrals_multi_segment_and_inf():
    # 세 구간 이상을 지나는 경우와 A = inf
    tl_t = [0.0, 1.0, 2.0, 3.0]
    tl_g = [0.0, 1.0, 2.0, 3.0]
    v, i, d = age_integrals(tl_t, tl_g, [0.5], [3.5], [0.0], math.inf)
    # 각 구간 AoI 0->1 톱니: [0.5,1] (0.5^2... ) = (1-0.25)/2, 가운데 2개 0.5씩, [3,3.5] 0.125
    assert abs(i[0] - (0.375 + 0.5 + 0.5 + 0.125)) < 1e-12
    assert v[0] == 0.0 and abs(d[0] - 3.0) < 1e-12
    v, i, d = age_integrals(tl_t, tl_g, [0.5], [3.5], [0.0], 0.75)
    # AoI > 0.75 인 시간: 구간마다 0.25 s(첫 구간 [0.5,1]에서도 0.25), 마지막 [3,3.5]는 0
    assert abs(v[0] - 0.75) < 1e-12


def test_no_data_and_late_first_receive():
    v, i, d = age_integrals([], [], [0.0, 5.0], [2.0, 6.0], [np.inf, np.inf], 1.0)
    assert list(v) == [2.0, 1.0] and list(d) == [0.0, 0.0]
    # 첫 수신이 이탈 뒤면 전 구간 위반
    v, i, d = age_integrals([0.0], [0.0], [1.0], [2.0], [5.0], 10.0)
    assert v[0] == 1.0 and d[0] == 0.0


def test_metricbook_window(layers3):
    book = MetricBook(layers3, t0=10.0, t1=20.0)
    # 방문 [5, 15]는 창에 [10, 15]만 들어간다. T4 A=0.3, 판 생성 9.9가 t=10부터
    book.on_age_segment(3, [10.0], [9.9], [5.0], [15.0], [10.0])
    assert abs(book.dwell[3] - 5.0) < 1e-12
    assert abs(book.viol[3] - (15.0 - 10.2)) < 1e-9
    book.on_backhaul(9.99, 3, 100)
    book.on_backhaul(10.0, 3, 100)
    book.on_backhaul(20.0, 3, 100)
    assert book.bh_bytes[3] == 100
    assert book.count_in_window([9.0, 10.0, 19.9, 20.0]) == 2


def test_aos_definition():
    # 판 생성 9가 t=10부터, 다음 판은 10.5에 생성. A=0.5, 방문 [10, 12], 첫 수신 10
    # aoi: AoI > 0.5 는 t > 9.5 -> 창 [10,12] 전부 2.0 s
    # aos: 위반 시작 = max(9.5, 10.5) = 10.5 -> 1.5 s
    v, _, _ = age_integrals([10.0], [9.0], [10.0], [12.0], [10.0], 0.5)
    assert abs(v[0] - 2.0) < 1e-12
    v, _, _ = age_integrals([10.0], [9.0], [10.0], [12.0], [10.0], 0.5, tl_next=[10.5])
    assert abs(v[0] - 1.5) < 1e-12
    # 다음 판이 없으면(inf) 위반 없음, 판이 없는 시간은 그대로 위반
    v, _, _ = age_integrals([10.0], [9.0], [9.0], [12.0], [10.0], 0.5, tl_next=[np.inf])
    assert abs(v[0] - 1.0) < 1e-12