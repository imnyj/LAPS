"""L0 mobility/extract.py: 궤적 -> 구역 진입, 이탈 사건 추출(시나리오마다 1회, npz 저장).

시각은 기록 시작(step 0 = meta.traj_t0) 기준 초다. 원본은 읽기만 한다.
"""
import json
import os
from pathlib import Path

import numpy as np

from mobility.zones import RsuLayout, parse_node

COLS = ("vid", "step", "x", "y", "speed", "edge", "lanepos")
FORMAT_VERSION = 3      # 2: 계획별 구역 안 경로 구간, RSU별 토픽 구간(Q1). 3: 구간 역할, 노드 통과 시각(demand.until)


def is_current(path):
    """저장된 구역 사건 파일이 현재 형식인가."""
    try:
        with np.load(path) as z:
            return json.loads(str(z["info"])).get("version") == FORMAT_VERSION
    except (OSError, KeyError, ValueError):
        return False


def _cross(x0, y0, x1, y1, cx, cy, radius, entering):
    """두 표본 사이 직선 이동에서 원 경계를 지나는 비율 tau(0~1)."""
    dx, dy = x1 - x0, y1 - y0
    fx, fy = x0 - cx, y0 - cy
    a = dx * dx + dy * dy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(entering, (-b - disc) / (2.0 * a), (-b + disc) / (2.0 * a))
    tau = np.where(a > 0, tau, 0.5)
    return np.clip(np.nan_to_num(tau, nan=0.5), 0.0, 1.0)


def _save_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def extract_zone_events(scn_dir, out_path, radius, speed_window, min_hist):
    scn_dir = Path(scn_dir)
    meta = json.loads((scn_dir / "meta.json").read_text())
    layout = RsuLayout.from_meta(meta, radius)
    sc = meta["scale"]
    edges = meta["edges"]

    # [X1] 궤적 조각을 읽고 표본마다 구역 번호를 붙인다
    parts = {k: [] for k in COLS}
    zparts = []
    for f in sorted(scn_dir.glob("traj_*.npz")):
        with np.load(f) as z:
            x = z["x"].astype(np.float32) * np.float32(sc["x"])
            y = z["y"].astype(np.float32) * np.float32(sc["y"])
            parts["vid"].append(z["vid"])
            parts["step"].append(z["step"].astype(np.int32))
            parts["x"].append(x)
            parts["y"].append(y)
            parts["speed"].append(z["speed"].astype(np.float32) * np.float32(sc["speed"]))
            parts["edge"].append(z["edge"])
            parts["lanepos"].append(z["lanepos"].astype(np.float32) * np.float32(sc["lanepos"]))
            zparts.append(layout.zone_of(x, y))
    cols = {k: np.concatenate(v) for k, v in parts.items()}
    zone = np.concatenate(zparts)
    del parts, zparts
    n_steps = int(cols["step"].max()) + 1

    # [X2] 차량, 시각 순으로 정렬한다
    order = np.lexsort((cols["step"], cols["vid"]))
    for k in COLS:
        cols[k] = cols[k][order]
    zone = zone[order]
    del order
    vid, step = cols["vid"], cols["step"]
    n = len(vid)
    first = np.ones(n, bool)
    first[1:] = vid[1:] != vid[:-1]
    last = np.ones(n, bool)
    last[:-1] = vid[1:] != vid[:-1]
    gid = np.cumsum(first) - 1
    gstart = np.flatnonzero(first)

    # [X3] 최근 평균 속도(창 speed_window 표본, 이력이 min_hist보다 짧으면 NaN)
    csum = np.cumsum(cols["speed"].astype(np.float64))

    def vbar(i):
        j = np.maximum(gstart[gid[i]], i - speed_window + 1)
        cnt = i - j + 1
        prev = np.where(j > 0, csum[np.maximum(j - 1, 0)], 0.0)
        v = (csum[i] - prev) / cnt
        return np.where(cnt >= min_hist, v, np.nan)

    # [X4] 구역 안 연속 구간(visit)을 찾고 진입, 이탈 시각을 보간한다
    zprev = np.empty_like(zone)
    zprev[0] = -2
    zprev[1:] = zone[:-1]
    znext = np.empty_like(zone)
    znext[-1] = -2
    znext[:-1] = zone[1:]
    inz = zone >= 0
    i0 = np.flatnonzero(inz & (first | (zone != zprev)))
    i1 = np.flatnonzero(inz & (last | (zone != znext)))
    assert len(i0) == len(i1)
    rsu = zone[i0].astype(np.int16)
    cx, cy = layout.rsu_xy[rsu, 0], layout.rsu_xy[rsu, 1]
    x, y = cols["x"].astype(np.float64), cols["y"].astype(np.float64)

    t_in = step[i0].astype(np.float64)
    c_in = np.zeros(len(i0), np.int8)
    f0 = first[i0]
    c_in[f0 & (step[i0] == 0)] = 1          # 기록 시작에 이미 구역 안
    c_in[f0 & (step[i0] > 0)] = 2           # 구역 안에서 나타남(출발)
    a = np.flatnonzero(~f0)
    p = i0[a] - 1
    tau = _cross(x[p], y[p], x[i0[a]], y[i0[a]], cx[a], cy[a], radius, True)
    t_in[a] = step[p] + tau * (step[i0[a]] - step[p])

    t_out = step[i1].astype(np.float64) + 1.0
    c_out = np.zeros(len(i1), np.int8)
    l1 = last[i1]
    c_out[l1 & (step[i1] == n_steps - 1)] = 1   # 기록 끝까지 구역 안
    c_out[l1 & (step[i1] < n_steps - 1)] = 2    # 구역 안에서 사라짐(도착)
    t_out[l1 & (step[i1] == n_steps - 1)] = float(n_steps)
    b = np.flatnonzero(~l1)
    q = i1[b] + 1
    tau = _cross(x[i1[b]], y[i1[b]], x[q], y[q], cx[b], cy[b], radius, False)
    t_out[b] = step[i1[b]] + tau * (step[q] - step[i1[b]])

    v_in = vbar(np.where(f0, i0, i0 - 1))
    v_in[f0] = np.nan
    v_out = vbar(i1)
    vis_g = gid[i0]

    # [X5] 차량별 경로상 RSU 계획, 시작 위치 s0, 실제 방문과 계획의 대응
    veh_db = np.load(scn_dir / "vehicles.npz")
    pos_of = {int(v): k for k, v in enumerate(veh_db["vid"])}
    ro, re_ = veh_db["route_offsets"], veh_db["route_edges"]
    n_veh = len(gstart)
    veh_vid = vid[gstart].astype(np.uint32)
    veh_t_known = step[gstart].astype(np.float64)
    veh_s0 = np.zeros(n_veh)
    plan_off = np.zeros(n_veh + 1, np.int64)
    plan_rsu, plan_in, plan_out = [], [], []
    plan_edges, plan_eoff = [], [0]          # 계획마다 구역 안 경로 구간(meta edge 번호)
    plan_role = []                           # 0 = 노드로 들어오는 구간, 1 = 노드에서 나가는 구간
    edge_idx = {e: k for k, e in enumerate(edges)}
    vis_k = np.full(len(i0), -1, np.int64)
    vis_ptr = np.searchsorted(vis_g, np.arange(n_veh + 1))
    n_s0_bad = 0
    for g in range(n_veh):
        k = pos_of[int(veh_vid[g])]
        names = [edges[e] for e in re_[ro[k]:ro[k + 1]]]
        geom = layout.route_geometry(names)
        r0 = gstart[g]
        s0 = layout.s_on_route(names, edges[cols["edge"][r0]], float(cols["lanepos"][r0]), geom)
        if not np.isfinite(s0):
            n_s0_bad += 1
            s0 = 0.0
        veh_s0[g] = s0
        plan = [pp for pp in layout.route_rsus(names) if pp[2] > s0 + 1e-6]
        base = len(plan_rsu)
        for r, si, so, enames in plan:
            plan_rsu.append(r)
            plan_in.append(si)
            plan_out.append(so)
            plan_edges.extend(edge_idx[e] for e in enames)
            plan_role.extend(0 if layout.node_rsu.get(parse_node(e.split("-")[1])) == r else 1 for e in enames)
            plan_eoff.append(len(plan_edges))
        plan_off[g + 1] = len(plan_rsu)
        ptr = 0
        for vi in range(vis_ptr[g], vis_ptr[g + 1]):
            for j in range(ptr, len(plan)):
                if plan[j][0] == rsu[vi]:
                    vis_k[vi] = base + j
                    ptr = j + 1
                    break

    # [X6] 노드 통과 시각(들어오는 구간을 벗어난 시각): 방문 표본 중 처음으로 들어오는 구간이 아닌 표본의 시각
    plan_edges_a = np.asarray(plan_edges, np.int64)
    plan_role_a = np.asarray(plan_role, np.int8)
    plan_eoff_a = np.asarray(plan_eoff, np.int64)
    edge_col = cols["edge"]
    t_node = t_out.copy()
    for vi in range(len(i0)):
        k = vis_k[vi]
        if k < 0:
            continue
        a, b = plan_eoff_a[k], plan_eoff_a[k + 1]
        ins = plan_edges_a[a:b][plan_role_a[a:b] == 0]
        if len(ins) == 0:
            t_node[vi] = t_in[vi]
            continue
        seg = edge_col[i0[vi]:i1[vi] + 1]
        off = np.flatnonzero(seg != ins[0])
        if len(off):
            t_node[vi] = min(max(float(step[i0[vi] + off[0]]), t_in[vi]), t_out[vi])

    topics = layout.topic_edges(edges)
    out = dict(
        veh_vid=veh_vid, veh_t_known=veh_t_known, veh_s0=veh_s0,
        veh_v0=np.full(n_veh, np.nan), veh_plan_off=plan_off,
        plan_rsu=np.asarray(plan_rsu, np.int16), plan_s_in=np.asarray(plan_in), plan_s_out=np.asarray(plan_out),
        plan_edge_off=plan_eoff_a, plan_edges=np.asarray(plan_edges, np.int32), plan_edge_role=plan_role_a,
        vis_t_node=t_node,
        topic_off=np.cumsum([0] + [len(x) for x in topics]).astype(np.int64),
        topic_edge=np.asarray([e for x in topics for e in x], np.int32),
        vis_veh=vis_g.astype(np.int32), vis_k=vis_k, vis_rsu=rsu, vis_t_in=t_in, vis_t_out=t_out,
        vis_c_in=c_in, vis_c_out=c_out, vis_v_in=v_in, vis_v_out=v_out,
        rsu_xy=layout.rsu_xy,
        info=np.array(json.dumps({
            "version": FORMAT_VERSION, "n_steps": n_steps, "radius": radius, "rows": int(n),
            "rec_mean_speed": meta.get("rec_mean_speed"), "n_unmatched": int((vis_k < 0).sum()),
            "n_s0_bad": n_s0_bad, "speed_window": speed_window, "min_hist": min_hist,
        })),
    )
    _save_atomic(out_path, **out)
    return out


def load_zone_events(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["info"] = json.loads(str(d["info"]))
    return d
