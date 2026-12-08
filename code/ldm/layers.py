"""L0 ldm/layers.py: LDM 4계층(발행 과정, 크기, A_max). 값은 config.md에서 온다."""
import math
from dataclasses import dataclass

from config import LAYER_NAMES

LAYERS = LAYER_NAMES


@dataclass(frozen=True)
class Layer:
    name: str
    period_s: float
    size_bytes: int
    a_max: float
    publish: str          # periodic_jitter | poisson | (period 0이면 갱신 없음)

    @property
    def rate(self):
        """발행률 nu(1/s). period 0은 갱신 없음."""
        return 0.0 if self.period_s <= 0 else 1.0 / self.period_s

    @property
    def finite(self):
        return math.isfinite(self.a_max)


def layers_from(cfg):
    return [Layer(d["name"], d["period_s"], d["size_B"], d["a_max_s"], d["publish"]) for d in cfg.layers]
