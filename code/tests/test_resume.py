"""(e) 재개 시험: 짧은 실행을 도중에 강제 종료한 뒤 재개해 결과 중복, 손상이 없는지 본다."""
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import REAL_ENV, REAL_EVAL_SEED, real_files_or_skip

CODE = Path(__file__).resolve().parents[1]
ARGS = ["--envs", REAL_ENV, "--seeds", str(REAL_EVAL_SEED), "--eps", "0.01,0.05",
        "--methods", "Proposed,PullOnly,EarlySub,Oracle", "--workers", "1"]
N_UNITS = 2 * 1 + 3          # Proposed x eps 2 + 나머지 3


def _cmd(*extra):
    return [sys.executable, str(CODE / "run.py"), *ARGS, *extra]


def _rows(runs):
    with open(runs / "results.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_kill_and_resume(cfg, tmp_path):
    real_files_or_skip(cfg)
    runs = tmp_path / "runs"
    env = dict(os.environ, LAYEREDAOI_RUNS=str(runs))
    # 1) 첫 단위의 DONE이 생기면 바로 강제 종료
    p = subprocess.Popen(_cmd(), cwd=CODE, env=env)
    t0 = time.time()
    while time.time() - t0 < 120:
        if runs.exists() and any(runs.glob("*/DONE")):
            break
        time.sleep(0.05)
    p.kill()
    p.wait()
    n_done_before = len(list(runs.glob("*/DONE")))
    assert 1 <= n_done_before < N_UNITS
    # 2) 재개: 남은 단위만 돌고 끝난다
    subprocess.run(_cmd(), cwd=CODE, env=env, check=True)
    rows = _rows(runs)
    keys = [r["key"] for r in rows]
    assert len(keys) == len(set(keys)) == N_UNITS
    assert len(list(runs.glob("*/DONE"))) == N_UNITS
    for r in rows:
        float(r["viol_all"]), float(r["bh_bytes"])          # 끊긴 행 없음
    # 3) 한 번 더 돌려도 새 단위가 없고 결과가 그대로다
    subprocess.run(_cmd(), cwd=CODE, env=env, check=True)
    assert [r["key"] for r in _rows(runs)] == keys
    # 4) DONE 없이 남은 반쯤 쓴 단위(row.csv만 있음)는 결과에 들어가지 않고 다시 실행된다
    victim = runs / keys[0]
    (victim / "DONE").unlink()
    (victim / "row.csv").write_text("key,env\nbroken", encoding="utf-8")
    subprocess.run(_cmd(), cwd=CODE, env=env, check=True)
    rows2 = _rows(runs)
    assert sorted(r["key"] for r in rows2) == sorted(keys)
    assert (victim / "DONE").exists()
    st = (runs / "status.json").read_text(encoding="utf-8")
    assert '"finished": true' in st


@pytest.mark.parametrize("flag", ["--fresh"])
def test_fresh_moves_to_backup(cfg, tmp_path, flag):
    real_files_or_skip(cfg)
    # --fresh는 프로젝트 backup/으로 옮기므로 실제 data/runs를 건드리지 않게 빈 임시 runs만 확인한다
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "marker").write_text("x")
    env = dict(os.environ, LAYEREDAOI_RUNS=str(runs))
    subprocess.run([sys.executable, str(CODE / "run.py"), *ARGS, "--methods", "PullOnly", flag], cwd=CODE, env=env,
                   check=True)
    assert not (runs / "marker").exists()
    backups = sorted((CODE.parent / "backup").glob("runs_*"))
    assert backups and (backups[-1] / "marker").exists()
    import shutil
    shutil.rmtree(backups[-1])
