"""LP1-07: SUMO 궤적 -> 구간(edge)별 초당 CAM 발생률 R(e, s) (data/t4cam/<env>_s<seed>.npz).

차량 i의 초당 CAM 수(1 s 표본 근사): clip(max(v/4, |dv|/0.5), 1, 10). 위치 4 m, 속도 0.5 m/s 규칙이다.
구간의 초당 판 수 R = min(10, 합)이고, 차량이 없으면 0이다. 저장은 uint8(R x 25, 분해능 0.04/s)이다.
원본 궤적은 읽기만 한다. 이미 있는 파일은 건너뛴다(재개 가능).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "t4cam"
Q = 25.0
VERSION = 1


def edge_rates(scn_dir, n_edges):
    meta = json.loads((scn_dir / "meta.json").read_text())
    sc = meta["scale"]
    vid, step, spd, edge = [], [], [], []
    for f in sorted(scn_dir.glob("traj_*.npz")):
        with np.load(f) as z:
            vid.append(z["vid"]); step.append(z["step"].astype(np.int32))
            spd.append(z["speed"].astype(np.float32) * np.float32(sc["speed"])); edge.append(z["edge"].astype(np.int64))
    vid, step, spd, edge = map(np.concatenate, (vid, step, spd, edge))
    o = np.lexsort((step, vid))
    vid, step, spd, edge = vid[o], step[o], spd[o], edge[o]
    dv = np.zeros_like(spd)
    same = vid[1:] == vid[:-1]
    dv[1:] = np.where(same, np.abs(spd[1:] - spd[:-1]), 0.0)
    r = np.clip(np.maximum(spd / 4.0, dv / 0.5), 1.0, 10.0)
    n_steps = int(step.max()) + 1
    R = np.zeros((n_edges, n_steps))
    ok = (edge >= 0) & (edge < n_edges)
    np.add.at(R, (edge[ok], step[ok]), r[ok])
    return np.minimum(R, 10.0)


def build_one(args):
    env, seed, mob_root = args
    out = OUT / f"{env}_s{seed}.npz"
    if out.exists():
        return env, seed, "skip"
    scn = Path(mob_root) / env / f"s{seed}"
    meta = json.loads((scn / "meta.json").read_text())
    R = edge_rates(scn, len(meta["edges"]))
    rq = np.clip(np.rint(R * Q), 0, 255).astype(np.uint8)
    tmp = out.with_name(out.stem + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, rq=rq, info=np.array(json.dumps({"version": VERSION, "q": Q, "env": env, "seed": seed})))
    os.replace(tmp, out)
    return env, seed, "ok"


def load_rates(env, seed):
    """R(e, s) float 배열. 파일이 없으면 FileNotFoundError."""
    with np.load(OUT / f"{env}_s{seed}.npz") as z:
        info = json.loads(str(z["info"]))
        assert info["version"] == VERSION
        return z["rq"].astype(np.float64) / info["q"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mob-root", required=True, help="SUMO trajectory root (same as mobility.root in config.md)")
    ap.add_argument("--seeds", default="1,2,3,4,5,11,12,13,14,15")
    ap.add_argument("--envs", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(a.mob_root)
    envs = a.envs.split(",") if a.envs else sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("d"))
    jobs = [(e, int(s), a.mob_root) for e in envs for s in a.seeds.split(",")]
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for env, seed, st in ex.map(build_one, jobs):
            done += 1
            print(f"{done}/{len(jobs)} {env} s{seed} {st}", flush=True)


if __name__ == "__main__":
    main()
