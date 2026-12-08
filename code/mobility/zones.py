"""L0 mobility/zones.py: RSU 위치, 반경, 경로 -> RSU 순서.

RSU 위치는 meta.json의 grid.rsu_xy(ReSwipe grid_net.rsu_positions와 같은 값: 9x9 교차로 중
한 칸 건너 5x5, 1 km 간격)를 그대로 쓴다. 노드 J{i}_{j}의 좌표는 x = pos[i], y = pos[j]이며
pos는 grid_net.axis_positions와 같은 규칙(가장자리 반 칸)으로 만든다.
"""
import numpy as np


def axis_positions(n, spacing):
    pos = [0.0]
    for i in range(1, n + 2):
        pos.append(pos[-1] + (spacing / 2.0 if i in (1, n + 1) else spacing))
    return pos


def parse_node(name):
    """'J3_5' -> (3, 5)."""
    i, j = name[1:].split("_")[:2]
    return int(i), int(j)


class RsuLayout:
    def __init__(self, rsu_xy, radius, n, spacing):
        self.rsu_xy = np.asarray(rsu_xy, dtype=np.float64)
        self.radius = float(radius)
        self.n = n
        self.pos = axis_positions(n, spacing)
        self.node_rsu = {}
        for r, (x, y) in enumerate(self.rsu_xy):
            i = self.pos.index(x)
            j = self.pos.index(y)
            self.node_rsu[(i, j)] = r

    @classmethod
    def from_meta(cls, meta, radius):
        g = meta["grid"]
        return cls(g["rsu_xy"], radius, g["intersections"], g["spacing_m"])

    @property
    def n_rsu(self):
        return len(self.rsu_xy)

    def node_xy(self, node):
        i, j = node
        return self.pos[i], self.pos[j]

    def zone_of(self, x, y):
        """좌표 배열 -> RSU 번호(반경 밖이면 -1)."""
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        z = np.full(x.shape, -1, dtype=np.int8)
        r2 = np.float32(self.radius ** 2)
        for r, (cx, cy) in enumerate(self.rsu_xy):
            m = (x - np.float32(cx)) ** 2 + (y - np.float32(cy)) ** 2 <= r2
            z[m] = r
        return z

    def route_geometry(self, edge_names):
        """경로 edge 이름 목록 -> (edge별 시작 누적거리 dict, 노드 누적거리 dict, 총 길이)."""
        edge_start = {}
        node_s = {}
        s = 0.0
        for k, e in enumerate(edge_names):
            a, b = e.split("-")
            na, nb = parse_node(a), parse_node(b)
            if k == 0:
                node_s.setdefault(na, 0.0)
            edge_start[e] = s
            xa, ya = self.node_xy(na)
            xb, yb = self.node_xy(nb)
            s += abs(xb - xa) + abs(yb - ya)
            node_s.setdefault(nb, s)
        return edge_start, node_s, s

    def route_rsus(self, edge_names):
        """경로상 RSU 순서: [(rsu, s_entry, s_exit, 구역 안 경로 구간 이름 목록)].

        구역 = 노드 중심 반경 R(경로 거리로 노드 ±R). 구역 안 구간은 그 노드로 들어오는 경로 edge와
        나가는 경로 edge다(인접 노드가 500 m, 가장자리 250 m 떨어져 다른 edge는 반경에 들지 않는다).
        """
        _, node_s, total = self.route_geometry(edge_names)
        out = []
        for node, s in sorted(node_s.items(), key=lambda kv: kv[1]):
            r = self.node_rsu.get(node)
            if r is None:
                continue
            edges = [e for e in edge_names
                     if parse_node(e.split("-")[1]) == node or parse_node(e.split("-")[0]) == node]
            out.append((r, max(s - self.radius, 0.0), min(s + self.radius, total), edges))
        return out

    def topic_edges(self, meta_edges):
        """RSU별 토픽 구간: 그 RSU 노드에 닿는 한 방향 edge(SUMO 내부 edge 제외)의 meta 번호 목록."""
        out = [[] for _ in range(self.n_rsu)]
        for k, e in enumerate(meta_edges):
            if e.startswith(":"):
                continue
            a, b = (parse_node(x) for x in e.split("-"))
            for node in (a, b):
                r = self.node_rsu.get(node)
                if r is not None:
                    out[r].append(k)
        return out

    def s_on_route(self, edge_names, edge_name, lanepos, geom=None):
        """궤적 표본(edge, lanepos) -> 경로상 누적거리. 내부 edge(':J..')는 그 노드 위치로 둔다."""
        edge_start, node_s, _ = geom if geom is not None else self.route_geometry(edge_names)
        if edge_name.startswith(":"):
            node = parse_node(edge_name[1:])
            return node_s.get(node, np.nan)
        if edge_name in edge_start:
            return edge_start[edge_name] + lanepos
        return np.nan
