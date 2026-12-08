"""LP1-05: T3만 한도 비율을 바꾸는 감도 옵션(--amax-layers T3)."""
import run


def _amax(c, name):
    return [L["a_max_s"] for L in c.layers if L["name"] == name][0]


def test_t3_only_ratio_changes_t3_only(cfg):
    base4, base3 = _amax(cfg, "T4"), _amax(cfg, "T3")
    c = cfg.__class__.__new__(cfg.__class__)
    c.__dict__.update(cfg.__dict__)
    c.amax_layers = ("T3",)
    c5 = c.with_amax_ratio(5.0)
    p3 = [L["period_s"] for L in cfg.layers if L["name"] == "T3"][0]
    assert abs(_amax(c5, "T3") - 5.0 * p3) < 1e-12
    assert _amax(c5, "T4") == base4                      # T4는 기본값 그대로
    assert _amax(cfg, "T3") == base3                     # 원본 설정은 바뀌지 않음
    both = cfg.with_amax_ratio(5.0)                      # 기본 동작(T3, T4 함께)은 그대로
    p4 = [L["period_s"] for L in cfg.layers if L["name"] == "T4"][0]
    assert abs(_amax(both, "T4") - 5.0 * p4) < 1e-12


def test_tags_keep_old_names_and_separate_new():
    assert run.ratio_tag(0.0) == "" and run.ratio_tag(1.5) == "__ar1.5"
    assert run.ratio_tag(1.5, ("T3",)) == "__t3ar1.5"
    old = run.Unit("d5_v50", "Proposed", 0.01, 11, 1.5)
    new = run.Unit("d5_v50", "Proposed", 0.01, 11, 1.5, ("T3",))
    assert old.key.endswith("__ar1.5") and new.key.endswith("__t3ar1.5") and old.key != new.key
    assert run.calib_file("d5_v50", "StatBound", 1.5, ("T3",)).name == "d5_v50__StatBound__t3ar1.5_grid.csv"
