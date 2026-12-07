#!/usr/bin/env python3
"""
R0: 규칙 기반 align (LargeST D7 ML -> OSM motorway 선분) + 인접행렬 생성

Align 규칙
  1. OSM way의 연속 두 노드 -> 방향 선분 A->B (motorway만 align 후보)
  2. 선분 = 시작점 A, 끝점 B, 방향 벡터 B-A
  3. 실제 거리: t=(P-A)·(B-A)/|B-A|^2 를 [0,1]로 잘라 투영점까지 거리
  4. 거리 오름차순으로 보며 노선 조건을 처음 통과하는 선분 선택
     - 노선 조건: 선분 way에 노선 번호(ref/relation)가 있을 때만 PeMS Fwy 번호 포함 여부 확인
     - 방향 조건·거리 제한·top-k 없음

센서 노드 연결 방식 (--mode)
  absorb (기본): S가 A와 B의 연결을 모두 가져감. A->B만 제거.
                 구현: A, B를 S 하나로 합침(union-find). 다른 엣지 길이는 그대로.
                 같은 노드로 합쳐진 센서끼리는 거리 0으로 서로 연결.
  split        : A->B를 A->S->B로 분할 (t 위치에 삽입, 길이 비례)

인접행렬
  A. LargeST 재현판: 직선 4 km 이내 쌍, 방향 최단경로 d, w=exp(-d^2/sigma^2), w<0.01 제거, 대각 1
  B. 물리 연결판: 다른 센서를 거치지 않고 처음 닿는 하류 센서만 연결 (가중치 = 경로 길이 m)

사용 예
  python build_adj_r0.py --meta ca_meta.csv --gpkg osm_d7/d7_graph_210101.gpkg --out osm_d7/adj_r0
  python build_adj_r0.py ... --mode split --out osm_d7/adj_r0_split
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components

EPS_LEN = 1e-3  # 길이 0 엣지 대신 쓰는 값 (m) - csgraph에서 0을 '엣지 없음'으로 보지 않도록


# ----------------------------------------------------------------------------
# 인자
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--meta", default="ca_meta.csv")
    p.add_argument("--gpkg", default="osm_d7/d7_graph_210101.gpkg")
    p.add_argument("--edge-layer", default=None, help="엣지 레이어 이름 (기본: 'edge'가 들어간 첫 레이어)")
    p.add_argument("--district", type=int, default=7)
    p.add_argument("--out", default="osm_d7/adj_r0")
    p.add_argument("--mode", choices=["absorb", "split"], default="absorb")
    p.add_argument("--align-highways", default="motorway")
    p.add_argument("--graph-highways", default="motorway,motorway_link")
    p.add_argument("--route-cols", default="ref,route_ref,route_refs,rel_ref",
                   help="노선 번호를 읽을 엣지 컬럼 후보 (있는 것만 사용)")
    p.add_argument("--u-col", default="u")
    p.add_argument("--v-col", default="v")
    p.add_argument("--way-col", default="osmid,way_id,id")
    p.add_argument("--sigma", type=float, default=4458.0)
    p.add_argument("--thr", type=float, default=0.01)
    p.add_argument("--radius", type=float, default=4000.0, help="A판 직선거리 쌍 한도 (m)")
    p.add_argument("--phys-limit", type=float, default=float("inf"), help="B판 탐색 한도 (m, 기본 제한 없음)")
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--replica", action="store_true", help="LargeST 규칙 재현판도 계산 (기본 끔)")
    return p.parse_args()


# ----------------------------------------------------------------------------
# 유틸
# ----------------------------------------------------------------------------
def first_highway(x):
    s = str(x).strip("[]")
    return s.split(",")[0].strip().strip("'\"")


def route_numbers(*vals):
    out = set()
    for v in vals:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        out.update(re.findall(r"\d+", str(v)))
    return frozenset(out)


def pems_route(fwy):
    m = re.search(r"(\d+)", str(fwy))
    return m.group(1) if m else None


def list_layers(path):
    try:
        import pyogrio
        return [l[0] for l in pyogrio.list_layers(path)]
    except Exception:
        import fiona
        return list(fiona.listlayers(path))


class DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        r = x
        while self.p[r] != r:
            r = self.p[r]
        while self.p[x] != r:
            self.p[x], x = r, self.p[x]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# ----------------------------------------------------------------------------
# 1. 데이터 읽기
# ----------------------------------------------------------------------------
def load_sensors(meta_path, district):
    m = pd.read_csv(meta_path)
    m = m[m["District"] == district].sort_values("ID2").reset_index(drop=True)
    pts = gpd.GeoSeries(gpd.points_from_xy(m["Lng"], m["Lat"]), crs=4326).to_crs(3310)
    m["x"], m["y"] = pts.x.values, pts.y.values
    m["route"] = m["Fwy"].map(pems_route)
    m["fwy_base"] = m["Fwy"].astype(str).str.split("-").str[0]
    return m


def load_segments(args):
    layers = list_layers(args.gpkg)
    layer = args.edge_layer or next((l for l in layers if "edge" in l.lower()), layers[0])
    e = gpd.read_file(args.gpkg, layer=layer).to_crs(3310).reset_index(drop=True)
    print(f"[load] layer={layer} rows={len(e):,} cols={list(e.columns)}")

    e["hw"] = e["highway"].map(first_highway)
    graph_hw = set(args.graph_highways.split(","))
    align_hw = set(args.align_highways.split(","))
    e = e[e["hw"].isin(graph_hw)].reset_index(drop=True)

    route_cols = [c for c in args.route_cols.split(",") if c in e.columns]
    way_col = next((c for c in args.way_col.split(",") if c in e.columns), None)
    has_uv = args.u_col in e.columns and args.v_col in e.columns
    print(f"[load] graph rows={len(e):,} route_cols={route_cols} way_col={way_col} u/v={has_uv}")

    node_key = {}

    def nid(k):
        if k not in node_key:
            node_key[k] = len(node_key)
        return node_key[k]

    def coord_key(xy):
        return ("c", round(xy[0], 2), round(xy[1], 2))

    rows = []
    for i, r in enumerate(e.itertuples(index=False)):
        geom = r.geometry
        if geom is None or geom.is_empty:
            continue
        coords = list(geom.coords) if geom.geom_type == "LineString" else \
            [c for g in geom.geoms for c in g.coords]
        if len(coords) < 2:
            continue
        keys = []
        for k, xy in enumerate(coords):
            if has_uv and k == 0:
                keys.append(("n", getattr(r, args.u_col)))
            elif has_uv and k == len(coords) - 1:
                keys.append(("n", getattr(r, args.v_col)))
            elif has_uv:
                keys.append(("i", i, k))  # 내부 꼭짓점 (단순화 안 했으면 거의 없음)
            else:
                keys.append(coord_key(xy))
        rn = route_numbers(*[getattr(r, c) for c in route_cols])
        for k in range(len(coords) - 1):
            (ax, ay), (bx, by) = coords[k][:2], coords[k + 1][:2]
            rows.append((nid(keys[k]), nid(keys[k + 1]), ax, ay, bx, by, i, rn))

    seg = pd.DataFrame(rows, columns=["a", "b", "ax", "ay", "bx", "by", "edge_row", "routes"])
    seg["len"] = np.hypot(seg.bx - seg.ax, seg.by - seg.ay)
    seg["hw"] = e["hw"].values[seg.edge_row]
    seg["is_align"] = seg["hw"].isin(align_hw)
    seg = seg[seg.a != seg.b].reset_index(drop=True)

    inv = {v: k for k, v in node_key.items()}
    osm_id = np.array([k[1] if k[0] == "n" else -1 for k in (inv[j] for j in range(len(inv)))],
                      dtype=object)
    print(f"[load] segments={len(seg):,} (align 후보 {seg.is_align.sum():,}) nodes={len(node_key):,}")
    return e, seg, osm_id, way_col


# ----------------------------------------------------------------------------
# 2. Align (R0)
# ----------------------------------------------------------------------------
def align(sensors, seg):
    ax, ay, bx, by = (seg[c].to_numpy() for c in ("ax", "ay", "bx", "by"))
    dx, dy = bx - ax, by - ay
    L2 = np.maximum(dx * dx + dy * dy, 1e-12)
    is_align = seg.is_align.to_numpy()

    no_info = seg.routes.map(len).to_numpy() == 0
    num_mask = {}
    for idx, rs in enumerate(seg.routes):
        for n in rs:
            num_mask.setdefault(n, np.zeros(len(seg), bool))[idx] = True

    out = []
    for s in sensors.itertuples(index=False):
        t = np.clip(((s.x - ax) * dx + (s.y - ay) * dy) / L2, 0.0, 1.0)
        qx, qy = ax + t * dx, ay + t * dy
        d = np.hypot(s.x - qx, s.y - qy)
        d = np.where(is_align, d, np.inf)

        nearest = int(np.argmin(d))
        valid = no_info | num_mask.get(s.route, np.zeros(len(seg), bool))
        dv = np.where(valid, d, np.inf)
        k = int(np.argmin(dv))
        out.append(dict(
            ID=s.ID, ID2=s.ID2, Fwy=s.Fwy, Direction=s.Direction, Lanes=s.Lanes,
            seg=k, a=int(seg.a[k]), b=int(seg.b[k]), t=float(t[k]),
            proj_x=float(qx[k]), proj_y=float(qy[k]), dist_m=float(dv[k]),
            nearest_dist_m=float(d[nearest]), skipped_by_route=bool(nearest != k),
            seg_routes=";".join(sorted(seg.routes[k])), edge_row=int(seg.edge_row[k]),
        ))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# 3. 그래프에 센서 노드 반영
# ----------------------------------------------------------------------------
def build_graph(seg, al, mode):
    n0 = int(max(seg.a.max(), seg.b.max())) + 1
    a, b, w = seg.a.to_numpy(), seg.b.to_numpy(), seg.len.to_numpy().copy()
    removed = np.zeros(len(seg), bool)
    removed[al.seg.unique()] = True  # A->B 제거 (두 모드 공통)

    if mode == "absorb":
        dsu = DSU(n0)
        for r in al.itertuples(index=False):
            dsu.union(r.a, r.b)
        root = np.array([dsu.find(i) for i in range(n0)])
        sensor_node = root[al.a.to_numpy()]
        ea, eb, ew = root[a[~removed]], root[b[~removed]], w[~removed]
        keep = ea != eb  # 합쳐진 노드 내부 엣지(자기 루프) 제거
        ea, eb, ew = ea[keep], eb[keep], ew[keep]
        n = n0
    else:  # split
        ea, eb, ew = [a[~removed]], [b[~removed]], [w[~removed]]
        sensor_node = np.empty(len(al), int)
        n = n0
        for k, grp in al.groupby("seg"):
            grp = grp.sort_values("t")
            prev, prev_t = int(seg.a[k]), 0.0
            for idx, r in grp.iterrows():
                sensor_node[idx] = n
                ea.append([prev]); eb.append([n]); ew.append([(r.t - prev_t) * seg.len[k]])
                prev, prev_t, n = n, r.t, n + 1
            ea.append([prev]); eb.append([int(seg.b[k])]); ew.append([(1 - prev_t) * seg.len[k]])
        ea, eb, ew = np.concatenate(ea), np.concatenate(eb), np.concatenate(ew)

    ew = np.maximum(ew, EPS_LEN)
    df = pd.DataFrame(dict(a=ea, b=eb, w=ew)).groupby(["a", "b"], as_index=False).w.min()
    G = csr_matrix((df.w.to_numpy(), (df.a.to_numpy(), df.b.to_numpy())), shape=(n, n))
    return G, np.asarray(sensor_node)


def endpoint_degree(seg):
    deg = pd.concat([seg.a, seg.b]).value_counts()
    return deg


# ----------------------------------------------------------------------------
# 4. 인접행렬
# ----------------------------------------------------------------------------
def sensor_path_dist(G, src_nodes, dst_nodes, limit, chunk):
    uniq = np.unique(src_nodes)
    pos = {u: i for i, u in enumerate(uniq)}
    D_u = np.full((len(uniq), len(dst_nodes)), np.inf)
    for s in range(0, len(uniq), chunk):
        d = dijkstra(G, directed=True, indices=uniq[s:s + chunk], limit=limit)
        D_u[s:s + chunk] = d[:, dst_nodes]
    return D_u[[pos[u] for u in src_nodes]]


def adj_largest(G, sensors, sn, args):
    lim = args.sigma * np.sqrt(np.log(1.0 / args.thr))
    D = sensor_path_dist(G, sn, sn, lim, args.chunk)
    same = sn[:, None] == sn[None, :]
    D[same] = 0.0  # 같은 노드에 합쳐진 센서
    xy = sensors[["x", "y"]].to_numpy()
    S = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    W = np.where((S <= args.radius) & np.isfinite(D), np.exp(-(D ** 2) / args.sigma ** 2), 0.0)
    W[W < args.thr] = 0.0
    np.fill_diagonal(W, 1.0)
    return W, D, S


def adj_physical(G, sn, args):
    """센서 노드의 나가는 엣지를 끊고, 센서마다 '출발용 복사 노드'를 붙여 첫 센서에서 멈추게 함."""
    G = G.tocsr()
    n = G.shape[0]
    uniq = np.unique(sn)
    pos = {u: i for i, u in enumerate(uniq)}

    keep = np.ones(n, bool)
    keep[uniq] = False
    Gc = G.tocoo()
    m = keep[Gc.row]
    rows, cols, data = [Gc.row[m]], [Gc.col[m]], [Gc.data[m]]
    for i, u in enumerate(uniq):  # 복사 노드 n+i 가 u의 나가는 엣지를 가짐
        s, e = G.indptr[u], G.indptr[u + 1]
        rows.append(np.full(e - s, n + i)); cols.append(G.indices[s:e]); data.append(G.data[s:e])
    H = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n + len(uniq), n + len(uniq)))

    Du = np.full((len(uniq), len(uniq)), np.inf)
    src = n + np.arange(len(uniq))
    for s in range(0, len(uniq), args.chunk):
        d = dijkstra(H, directed=True, indices=src[s:s + args.chunk], limit=args.phys_limit)
        Du[s:s + args.chunk] = d[:, uniq]
    np.fill_diagonal(Du, np.inf)  # 자기 자신으로 돌아오는 경로 제외
    # 최단경로 규칙: 막지 않은 그래프 G의 최단거리와 같을 때만 연결
    #   (센서를 막아서 진출로·평행 차도로 우회해야 닿는 센서는 제외)
    Dg = np.full((len(uniq), len(uniq)), np.inf)
    for s in range(0, len(uniq), args.chunk):
        d = dijkstra(G, directed=True, indices=uniq[s:s + args.chunk], limit=args.phys_limit)
        Dg[s:s + args.chunk] = d[:, uniq]
    Du[~(Du <= Dg + 1.0)] = np.inf
    idx = np.array([pos[u] for u in sn])
    D = Du[idx][:, idx]
    same = sn[:, None] == sn[None, :]
    D[same] = 0.0
    np.fill_diagonal(D, np.inf)
    return D


def edge_table(W, D, S, sensors, kind):
    i, j = np.nonzero(W if kind == "largest" else np.isfinite(D))
    if kind == "largest":
        m = i != j
        i, j = i[m], j[m]
    t = pd.DataFrame(dict(i=i, j=j))
    t["ID_i"], t["ID_j"] = sensors.ID.values[i], sensors.ID.values[j]
    t["Fwy_i"], t["Fwy_j"] = sensors.Fwy.values[i], sensors.Fwy.values[j]
    t["path_m"] = D[i, j]
    t["straight_m"] = S[i, j]
    if kind == "largest":
        t["w"] = W[i, j]
    same_route = sensors.fwy_base.values[i] == sensors.fwy_base.values[j]
    same_dir = sensors.Direction.values[i] == sensors.Direction.values[j]
    t["category"] = np.select([same_route & same_dir, same_route & ~same_dir],
                              ["same_route_same_dir", "same_route_opp_dir"], "other_route")
    return t


# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sensors = load_sensors(args.meta, args.district)
    print(f"[meta] D{args.district} sensors={len(sensors):,}")
    e, seg, osm_id, way_col = load_segments(args)

    # --- align
    al = align(sensors, seg)
    deg = endpoint_degree(seg)
    al["a_osm"], al["b_osm"] = osm_id[al.a], osm_id[al.b]
    al["a_deg"] = al.a.map(deg).fillna(0).astype(int)
    al["b_deg"] = al.b.map(deg).fillna(0).astype(int)
    al["t_clamped"] = (al.t <= 0) | (al.t >= 1)
    al["clamped_at_junction"] = ((al.t <= 0) & (al.a_deg >= 3)) | ((al.t >= 1) & (al.b_deg >= 3))
    for c in [way_col, "highway", "ref", "lanes", "hov", "hov:lanes", "toll", "access", "name"]:
        if c and c in e.columns:
            al[f"osm_{c}"] = e[c].values[al.edge_row]

    # --- 그래프 + 인접행렬
    G, sn = build_graph(seg, al, args.mode)
    al["graph_node"] = sn
    al["shared_node_n"] = al.groupby("graph_node").ID.transform("size")
    al.to_csv(out / "align_r0.csv", index=False)

    D_ph = adj_physical(G, sn, args)
    np.save(out / "dist_r0_physical.npy", D_ph)
    np.save(out / "adj_r0_physical.npy", np.isfinite(D_ph).astype(np.uint8))
    sensors[["ID", "ID2", "Fwy", "Direction"]].to_csv(out / "node_order.csv", index=False)
    xy = sensors[["x", "y"]].to_numpy()
    S = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    et_ph = edge_table(None, D_ph, S, sensors, "physical")
    et_ph.to_csv(out / "edges_r0_physical.csv", index=False)
    if args.replica:
        W, D_lg, _ = adj_largest(G, sensors, sn, args)
        np.save(out / "adj_r0_largest.npy", W); np.save(out / "dist_r0_largest.npy", D_lg)
        edge_table(W, D_lg, S, sensors, "largest").to_csv(out / "edges_r0_largest.csv", index=False)

    # --- 요약
    def comp(Wb):
        nc, lab = connected_components(csr_matrix(Wb), directed=True, connection="weak")
        return int(nc), int(np.bincount(lab).max())

    P = np.isfinite(D_ph)
    nc_ph, big_ph = comp(P)
    summary = dict(
        mode=args.mode, n_sensors=len(sensors),
        align=dict(
            dist_median=float(al.dist_m.median()), dist_p90=float(al.dist_m.quantile(.9)),
            dist_max=float(al.dist_m.max()), n_over_20m=int((al.dist_m > 20).sum()),
            skipped_by_route=int(al.skipped_by_route.sum()),
            t_clamped=int(al.t_clamped.sum()), clamped_at_junction=int(al.clamped_at_junction.sum()),
            sensors_sharing_node=int((al.shared_node_n > 1).sum()),
        ),
        physical=dict(
            edges=int(P.sum()), out_deg_counts=pd.Series(P.sum(1)).value_counts().sort_index().to_dict(),
            no_downstream=int((P.sum(1) == 0).sum()), no_upstream=int((P.sum(0) == 0).sum()),
            components=nc_ph, largest_component=big_ph,
            by_category=et_ph.category.value_counts().to_dict(),
            path_median_by_category=et_ph.groupby("category").path_m.median().round(0).to_dict(),
        ),
    )
    summary = json.loads(json.dumps(summary, default=lambda o: int(o) if isinstance(o, np.integer) else str(o)))
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
