"""(a) 구역 사건 추출이 궤적과 맞는지: 손 계산 사례와 실제 궤적 표본 대조."""
import json

import numpy as np
import pytest

from conftest import REAL_ENV, REAL_FIT_SEED
from mobility.extract import _cross, load_zone_events
from mobility.zones import RsuLayout
from scenario import Scenario


def test_cross_hand():
    # 중심 (0,0), R=300. (0,-400) -> (0,-250): y=-300을 지나는 비율 = 100/150
    tau = _cross(np.array([0.0]), np.array([-400.0]), np.array([0.0]), np.array([-250.0]),
                 np.array([0.0]), np.array([0.0]), 300.0, np.array([True]))
    assert abs(tau[0] - 2.0 / 3.0) < 1e-12
    # 나갈 때: (0,250) -> (0,310): y=300에서 50/60
    tau = _cross(np.array([0.0]), np.array([250.0]), np.array([0.0]), np.array([310.0]),
                 np.array([0.0]), np.array([0.0]), 300.0, np.array([False]))
    assert abs(tau[0] - 50.0 / 60.0) < 1e-12


def test_route_rsus_hand():
    # 9x9, 500 m: pos = [0, 250, 750, ..., 4250, 4500]. RSU는 (1,1),(1,3),...
    lay = RsuLayout([[250.0, 250.0], [250.0, 1250.0], [1250.0, 250.0]], 300.0, 9, 500.0)
    # J1_0 -> J1_1 -> J1_2 -> J1_3 -> J2_3 -> J3_3: 250 + 500 + 500 + 500 + 500
    route = ["J1_0-J1_1", "J1_1-J1_2", "J1_2-J1_3", "J1_3-J2_3", "J2_3-J3_3"]
    plan = lay.route_rsus(route)
    # (1,1)=RSU0 at s=250 -> [0, 550]; (1,3)=RSU1 at s=1250 -> [950, 1550]; (3,3)는 이 배치에 없음
    assert plan == [(0, 0.0, 550.0, ["J1_0-J1_1", "J1_1-J1_2"]), (1, 950.0, 1550.0, ["J1_2-J1_3", "J1_3-J2_3"])]
    # 토픽 구간: RSU 노드에 닿는 한 방향 edge, 내부 edge 제외
    meta_edges = [":J1_1_0", "J1_0-J1_1", "J1_1-J1_0", "J1_1-J1_2", "J2_2-J2_3", "J1_3-J2_3"]
    assert lay.topic_edges(meta_edges) == [[1, 2, 3], [5], []]
    assert lay.s_on_route(route, "J1_2-J1_3", 10.0) == 760.0
    assert lay.s_on_route(route, ":J1_3_4", 0.0) == 1250.0


@pytest.fixture(scope="module")
def real():
    scn = Scenario(__import__("config").load_config().mobility_root, REAL_ENV, REAL_FIT_SEED)
    if not scn.zone_file.exists() or not scn.path.exists():
        pytest.skip("원본 또는 zone_events 없음")
    return scn, load_zone_events(scn.zone_file)


def _veh_traj(scn, vid):
    meta = json.loads((scn.path / "meta.json").read_text())
    sc = meta["scale"]
    st, xs, ys = [], [], []
    for f in sorted(scn.path.glob("traj_*.npz")):
        with np.load(f) as z:
            m = z["vid"] == vid
            st.append(z["step"][m]); xs.append(z["x"][m] * sc["x"]); ys.append(z["y"][m] * sc["y"])
    st = np.concatenate(st)
    o = np.argsort(st)
    return st[o], np.concatenate(xs)[o], np.concatenate(ys)[o]


def test_visits_match_trajectory(real):
    scn, ze = real
    rng = np.random.default_rng(0)
    cand = np.flatnonzero((ze["vis_c_in"] == 0) & (ze["vis_c_out"] == 0))
    R = ze["info"]["radius"]
    for vi in rng.choice(cand, 6, replace=False):
        vid = int(ze["veh_vid"][ze["vis_veh"][vi]])
        cx, cy = ze["rsu_xy"][ze["vis_rsu"][vi]]
        st, x, y = _veh_traj(scn, vid)
        d = np.hypot(x - cx, y - cy)
        t_in, t_out = ze["vis_t_in"][vi], ze["vis_t_out"][vi]
        k0 = int(np.floor(t_in))
        # 진입 직전 표본은 밖, 직후 표본은 안. 손 계산(직선 보간)과 같은 값
        i = np.searchsorted(st, k0)
        assert st[i] == k0 and d[i] > R and d[i + 1] <= R
        tau = _cross(x[i:i+1], y[i:i+1], x[i+1:i+2], y[i+1:i+2], np.array([cx]), np.array([cy]), R, np.array([True]))
        assert abs(t_in - (k0 + tau[0])) < 1e-9
        # 체류 중 모든 표본은 안, 이탈 직후 표본은 밖
        inside = (st > t_in) & (st < t_out)
        assert np.all(d[inside] <= R + 1e-3)
        j = np.searchsorted(st, int(np.floor(t_out)))
        assert d[j] <= R and d[j + 1] > R


def test_plan_order(real):
    _, ze = real
    assert ze["info"]["n_unmatched"] == 0
    # 차량별 실제 방문의 계획 첨자는 시각 순으로 증가하고 같은 RSU를 가리킨다
    for g in range(0, len(ze["veh_vid"]), 97):
        vis = np.flatnonzero(ze["vis_veh"] == g)
        ks = ze["vis_k"][vis]
        assert np.all(np.diff(ks) > 0)
        assert np.all(ze["plan_rsu"][ks] == ze["vis_rsu"][vis])
        assert np.all(np.diff(ze["vis_t_in"][vis]) > 0)
