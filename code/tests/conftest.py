import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from config import load_config  # noqa: E402
from ldm.layers import layers_from  # noqa: E402
from mobility.predictor import LEVELS, ArrivalPredictor  # noqa: E402
from scenario import Scenario  # noqa: E402

REAL_ENV, REAL_FIT_SEED, REAL_EVAL_SEED = "d2.5_v50", 1, 11


@pytest.fixture(scope="session")
def cfg():
    """합성 사례용 설정. 합성 구역 사건에는 CAM 발생률이 없으므로 T4는 고정 주기(periodic_jitter)로 둔다.
    CAM 발행은 tests/test_cam.py와 실제 궤적 시험(load_config 직접 사용)에서 본다."""
    c = load_config()
    for L in c.layers:
        if L.get("publish") == "cam":
            L["publish"] = "periodic_jitter"
    return c


@pytest.fixture(scope="session")
def layers(cfg):
    return layers_from(cfg)


@pytest.fixture
def cfg0(cfg):
    """예열 0 s 설정(합성 사례용). T3, T4 한도는 주기의 3배(T4 0.3 s, T3 3 s)로 고정한다."""
    c = cfg.with_amax_ratio(3.0)
    c.warmup_s = 0.0
    return c


@pytest.fixture
def layers3(cfg0):
    return layers_from(cfg0)


def fake_stats(eps=(0.001, 0.005, 0.01, 0.02, 0.05, 0.1), D=60.0, L=2.0):
    """합성 사례용 토픽 통계(meta edge 0, 1, RSU 0)."""
    ne = len(eps)
    return {"eps": np.array(eps), "D_edge": np.array([D, D]), "D_rsu": np.array([D]),
            "L_edge": np.full((2, ne), L), "L_rsu": np.full((1, ne), L), "D_all": np.array(D),
            "L_all": np.full(ne, L)}


def synthetic_ze(n_steps=300, visits=((100.0, 160.0),), s_in=1000.0, s_out=1600.0, v0=10.0, edges=(0,),
                 t_node=None):
    """RSU 1개(토픽 구간 meta edge 0, 1), 차량 1대(t=0 등장), 경로상 RSU 1개, 실제 방문 목록.
    edges: 방문의 구역 안 경로 구간(기본은 구간 0 하나 -> 방문당 수요 1개). 구간이 둘이면 첫째가 들어오는 구간
    (역할 0), 하나면 나가는 구간(역할 1)이다. t_node: 노드 통과 시각(기본 = 구역 이탈)."""
    nv = len(visits)                       # 방문마다 차량 1대(vid 7, 8, ...)
    ne = len(edges)
    return {
        "veh_vid": np.arange(7, 7 + nv, dtype=np.uint32), "veh_t_known": np.zeros(nv), "veh_s0": np.zeros(nv),
        "veh_v0": np.full(nv, v0), "veh_plan_off": np.arange(nv + 1),
        "plan_rsu": np.zeros(nv, np.int16), "plan_s_in": np.full(nv, s_in), "plan_s_out": np.full(nv, s_out),
        "plan_edge_off": np.arange(nv + 1) * ne, "plan_edges": np.tile(np.array(edges, np.int32), nv),
        "plan_edge_role": np.tile(np.array([0, 1][-ne:], np.int8), nv),
        "vis_t_node": np.array([v[1] if t_node is None else t_node for v in visits]),
        "topic_off": np.array([0, 2]), "topic_edge": np.array([0, 1], np.int32),
        "vis_veh": np.arange(nv, dtype=np.int32), "vis_k": np.arange(nv, dtype=np.int64),
        "vis_rsu": np.zeros(nv, np.int16),
        "vis_t_in": np.array([v[0] for v in visits]), "vis_t_out": np.array([v[1] for v in visits]),
        "vis_c_in": np.zeros(nv, np.int8), "vis_c_out": np.zeros(nv, np.int8),
        "vis_v_in": np.full(nv, v0), "vis_v_out": np.full(nv, v0),
        "rsu_xy": np.array([[0.0, 0.0]]), "info": {"n_steps": n_steps},
    }


def zero_predictor(lam=0.01):
    q = np.zeros(len(LEVELS))
    return ArrivalPredictor(np.stack([q] * 4), q, 10.0, 0.5, np.array([lam]), lam_edge=np.array([lam, lam]))


def real_files_or_skip(cfg, env=REAL_ENV, seeds=(REAL_EVAL_SEED,)):
    from run import predictor_file
    files = [Scenario(cfg.mobility_root, env, s).zone_file for s in seeds] + [predictor_file(env)]
    if not all(f.exists() for f in files):
        pytest.skip("zone_events/predictor 없음: run.py --stop-after predictor 먼저 실행")
