"""L0 scenario.py: 시나리오 색인(환경, seed, 실측 라벨)."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from config import ROOT

DATA = ROOT / "data"


def parse_env(env):
    m = re.fullmatch(r"d([\d.]+)_v(\d+)", env)
    if not m:
        raise ValueError(f"bad env name {env}")
    return float(m.group(1)), int(m.group(2))


@dataclass(frozen=True)
class Scenario:
    root: str
    env: str
    seed: int

    @property
    def path(self):
        return Path(self.root) / self.env / f"s{self.seed}"

    @property
    def label(self):
        """설정 라벨(밀도, 제한속도)과 실측 라벨(measured.json)."""
        d, v = parse_env(self.env)
        out = {"density": d, "speed_kmh": v}
        mp = self.path / "measured.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            out.update({"meas_density": m.get("density"), "meas_speed_kmh": m.get("speed_kmh")})
        return out

    @property
    def seeds(self):
        return sorted(int(p.name[1:]) for p in (Path(self.root) / self.env).glob("s*") if p.name[1:].isdigit())

    @property
    def zone_file(self):
        return DATA / "zone_events" / f"{self.env}_s{self.seed}.npz"


def list_scenarios(cfg, envs=None):
    """envs가 'all'이면 원본 폴더의 모든 환경을 밀도, 속도 순으로 돌려준다.

    원본 폴더(mobility.root, Windows 경로)가 없으면(워크스테이션 sens 실행) 이미 추출한 data/zone_events
    파일 이름에서 환경 목록을 만든다. 이때 추출 단계는 파일이 있어 건너뛰므로 원본에 접근하지 않는다.
    """
    root = Path(cfg.mobility_root)
    if envs is None:
        envs = cfg.envs
    if envs == "all":
        if root.is_dir():
            names = [p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"d[\d.]+_v\d+", p.name)]
        else:
            names = sorted({m.group(1) for p in (DATA / "zone_events").glob("*.npz")
                            if (m := re.fullmatch(r"(d[\d.]+_v\d+)_s\d+\.npz", p.name))})
    else:
        names = [e.strip() for e in envs.split(",") if e.strip()]
    return sorted(names, key=parse_env)
