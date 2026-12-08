"""L0 ldm/cam.py: T4 CAM 발행용 구간별 초당 발생률 R(e, s) 읽기(만드는 쪽은 tools/build_t4cam.py)."""
import json

import numpy as np

from config import ROOT

CAM_DIR = ROOT / "data" / "t4cam"
CAM_VERSION = 1


def load_rates(env, seed):
    """R(e, s) float 배열(e = meta edge 번호, s = 기록 시작 기준 초). 파일이 없으면 FileNotFoundError."""
    with np.load(CAM_DIR / f"{env}_s{seed}.npz") as z:
        info = json.loads(str(z["info"]))
        assert info["version"] == CAM_VERSION, info
        return z["rq"].astype(np.float64) / float(info["q"])
