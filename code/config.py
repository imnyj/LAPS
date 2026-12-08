"""L0 config.py: config.md 표를 읽어 SimConfig를 만든다. 값은 코드에 두지 않는다."""
import copy
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_MD = ROOT / "config.md"
LAYER_NAMES = ("T1", "T2", "T3", "T4")


def _parse_scalar(s):
    s = s.strip()
    if s.lower() in ("inf", "+inf"):
        return math.inf
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _parse_range(s):
    """'1-5' -> [1..5], '11,12' -> [11, 12]."""
    out = []
    for part in str(s).split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            out.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        elif part:
            out.append(int(part))
    return out


def _parse_list(s):
    return [float(x) for x in str(s).split(",") if x.strip()]


def read_md_table(path):
    """config.md의 모든 표에서 `| 키 | 값 | ...` 행을 dict로 읽는다."""
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or cells[0] in ("키", "") or set(cells[0]) <= set("-: "):
            continue
        rows[cells[0]] = cells[1]
    return rows


@dataclass
class SimConfig:
    raw: dict
    layers: list = field(default_factory=list)       # [{name, period_s, size_B, a_max_s, publish}]
    rsu: dict = field(default_factory=dict)          # radius_m
    backhaul: dict = field(default_factory=dict)     # delay_s
    radio: dict = field(default_factory=dict)        # rate_bps, proc_s
    ctrl_B: int = 0
    predictor: dict = field(default_factory=dict)
    proposed: dict = field(default_factory=dict)
    calib: dict = field(default_factory=dict)
    eps: list = field(default_factory=list)
    envs: str = "all"
    seeds_fit: list = field(default_factory=list)
    seeds_eval: list = field(default_factory=list)
    warmup_s: float = 0.0
    sim_s: float = 0.0
    workers: int = 1
    mobility_root: str = ""
    jitter_frac: float = 0.0
    topic_unit: str = "edge_dir"     # edge_dir | zone
    viol_def: str = "aos"           # aos | aoi
    pull_refresh: str = "on_expiry" # on_expiry | once
    leave_detect_s: float = 0.0
    amax_ratio_sweep: list = field(default_factory=list)
    amax_ratio: float = 0.0          # 0 = 계층 표 값, >0 = amax_layers 한도 = 비율 x 발행 주기(민감도)
    amax_layers: tuple = ("T3", "T4")  # 비율을 적용할 계층(LP1-05: T3만 바꾸는 감도는 ("T3",))
    pull_lead: str = "rtt_radio"     # rtt_radio | rtt | none
    prefetch_rule: str = "if_error_lt_valid"
    eps_meaning: str = "first_receive_late"
    t2_pull_hold: str = "until_new"  # until_new | none
    stats_from_fit: bool = True
    end_rule: str = "detect"
    demand_until: str = "edge_exit"  # edge_exit | zone_exit
    late_basis: str = "a_max"
    prefetch_valid: str = "worst_or_quantile"
    phase_axes: str = "amax_ratio,sigma_over_H"
    sweep_envs: str = "all"

    @classmethod
    def from_md(cls, path=CONFIG_MD):
        r = read_md_table(path)
        cfg = cls(raw=r)
        default_pub = r["layer.publish"]
        for name in LAYER_NAMES:
            cfg.layers.append({
                "name": name,
                "period_s": float(_parse_scalar(r[f"layer.{name}.period_s"])),
                "size_B": int(float(r[f"layer.{name}.size_B"])),
                "a_max_s": float(_parse_scalar(r[f"layer.{name}.a_max_s"])),
                "publish": r.get(f"layer.{name}.publish", default_pub),
            })
        cfg.jitter_frac = float(r["layer.jitter_frac"])
        cfg.rsu = {"radius_m": float(r["rsu.radius_m"])}
        cfg.backhaul = {"delay_s": float(r["backhaul.delay_s"])}
        cfg.radio = {"rate_bps": float(r["radio.rate_bps"]), "proc_s": float(r["radio.proc_s"])}
        cfg.ctrl_B = int(float(r["ctrl.size_B"]))
        cfg.predictor = {
            "speed_window_s": int(float(r["predictor.speed_window_s"])),
            "min_hist_s": int(float(r["predictor.min_hist_s"])),
            "v_floor_mps": float(r["predictor.v_floor_mps"]),
            "hop_buckets": int(float(r["predictor.hop_buckets"])),
        }
        cfg.proposed = {"window_s": float(r["proposed.window_s"])}
        cfg.calib = {
            "seeds": _parse_range(r["calib.seeds"]),
            "statbound_ca": _parse_list(r["calib.statbound_ca"]),
            "rea_mult": _parse_list(r["calib.rea_mult"]),
            "rsuc_mult": _parse_list(r["calib.rsuc_mult"]),
        }
        cfg.eps = _parse_list(r["eps_sweep"])
        cfg.envs = r["envs"]
        cfg.seeds_fit = _parse_range(r["seeds.fit"])
        cfg.seeds_eval = _parse_range(r["seeds.eval"])
        cfg.warmup_s = float(r["warmup_s"])
        cfg.sim_s = float(r["sim_s"])
        cfg.workers = int(r["workers"])
        cfg.mobility_root = r["mobility.root"]
        cfg.topic_unit = r["topic.unit"]
        cfg.viol_def = r["viol.def"]
        cfg.pull_refresh = r["pull.refresh"]
        cfg.leave_detect_s = float(r["leave.detect_s"])
        if cfg.topic_unit not in ("edge_dir", "zone") or cfg.viol_def not in ("aos", "aoi") \
                or cfg.pull_refresh not in ("on_expiry", "once"):
            raise ValueError("bad topic.unit / viol.def / pull.refresh")
        cfg.amax_ratio_sweep = _parse_list(r["amax_ratio_sweep"])
        cfg.pull_lead = r["pull.lead"]
        cfg.prefetch_rule = r["prefetch.rule"]
        cfg.eps_meaning = r["eps.meaning"]
        cfg.t2_pull_hold = r["T2.pull_hold"]
        cfg.stats_from_fit = r["stats.from_fit"].lower() == "true"
        cfg.end_rule = r["end.rule"]
        cfg.demand_until = r["demand.until"]
        cfg.late_basis = r["late.basis"]
        cfg.prefetch_valid = r["prefetch.valid"]
        cfg.phase_axes = r["phase.axes"]
        cfg.sweep_envs = r["sweep.envs"]
        cfg.proposed["lambda_prior_weight"] = float(r["proposed.lambda_prior_weight"])
        if (cfg.demand_until not in ("edge_exit", "zone_exit") or cfg.late_basis != "a_max"
                or cfg.prefetch_valid != "worst_or_quantile"):
            raise ValueError("v3 이후 수정 표 값이 구현된 선택지가 아니다")
        if (cfg.pull_lead not in ("rtt_radio", "rtt", "none") or cfg.prefetch_rule != "if_error_lt_valid"
                or cfg.eps_meaning != "first_receive_late" or cfg.t2_pull_hold not in ("until_new", "none")
                or cfg.end_rule != "detect" or not cfg.stats_from_fit):
            raise ValueError("config 경계와 pull 세부 값이 구현된 선택지가 아니다")
        return cfg

    def with_amax_ratio(self, ratio):
        """민감도 실행용 사본: amax_layers(기본 T3, T4) 한도 = ratio x 발행 주기."""
        c = copy.deepcopy(self)
        c.amax_ratio = float(ratio)
        for L in c.layers:
            if L["name"] in c.amax_layers:
                L["a_max_s"] = float(ratio) * L["period_s"]
        return c

    def pull_lead_s(self, layer_idx):
        """만료 전 요청 여유 g(pull.lead).
        rtt_radio = 백홀 왕복 + 무선 처리 + 전송(2 d_b + tau_r, 사용자 결정), rtt = 2 d_b + 처리, none = 0."""
        if self.pull_lead == "rtt_radio":
            return 2.0 * self.backhaul["delay_s"] + self.radio_delay(layer_idx)
        if self.pull_lead == "rtt":
            return 2.0 * self.backhaul["delay_s"] + self.radio["proc_s"]
        return 0.0

    def radio_delay(self, layer_idx):
        """RSU -> 차량 하향 지연 = 크기/전송률 + 처리 지연(TS 22.186 근거)."""
        return self.layers[layer_idx]["size_B"] * 8.0 / self.radio["rate_bps"] + self.radio["proc_s"]


def load_config(path=CONFIG_MD):
    return SimConfig.from_md(path)
