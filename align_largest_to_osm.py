"""
LargeST D7 ML 노드를 OSM motorway 선분에 정렬(align).

규칙
 1. OSM motorway way에서 연속한 두 노드마다 방향 있는 선분 A→B를 만든다.
 2. 각 선분은 시작점 A, 끝점 B, 방향 벡터 (B − A)로 표현한다.
 3. PeMS 노드 P에서 각 선분까지 실제 거리를 구한다.
    - 수선의 발이 A~B 사이: 수선의 발까지 거리 (수선의 발 위치 저장)
    - 아니면: A, B 중 가까운 점까지 거리
 4. 실제 거리 오름차순으로 보면서, 아래 조건을 만족하는 첫 선분 위로 정렬한다. (거리 제한 없음)
    - 고속도로 번호: OSM 선분에 노선 정보(way ref 또는 노선 relation)가 있을 때만 비교, PeMS Fwy가 있어야 함
    - 방향: 진행 방향과 선분 방향 벡터의 각이 90° 미만 (내적 > 0)
      진행 방향 = 같은 Fwy·Dir 센서를 Abs_PM 순(N·E 증가, S·W 감소)으로 놓고 앞뒤 센서 위치 차

사용 (Lane 폴더):
    python align_largest_to_osm.py --gpkg osm_d7/d7_graph_210101.gpkg \
        --pems d07_text_meta_2021_03_27.txt --largest ca_meta.csv --out osm_d7/align_v1.csv
"""
import argparse
import re

import numpy as np
import pandas as pd
from pyproj import Transformer

ap = argparse.ArgumentParser()
ap.add_argument("--gpkg", help="build_osm_d7_graph.py 출력 gpkg (edges/nodes 레이어)")
ap.add_argument("--edges-csv", help="(대안) u,v,highway,ref,routes,osmid 열이 있는 엣지 CSV")
ap.add_argument("--nodes-csv", help="(대안) osmid,x,y 열이 있는 노드 CSV")
ap.add_argument("--pems", required=True)
ap.add_argument("--largest", required=True)
ap.add_argument("--out", default="align_v1.csv")
a = ap.parse_args()

# ── OSM motorway 선분 ─────────────────────────────────────────────
if a.gpkg:
    import geopandas as gpd
    E = gpd.read_file(a.gpkg, layer="edges",
                      columns=["u", "v", "highway", "ref", "routes", "osmid"], read_geometry=False)
    Nd = gpd.read_file(a.gpkg, layer="nodes", columns=["osmid"])
    Nd["x"], Nd["y"] = Nd.geometry.x, Nd.geometry.y
    Nd = pd.DataFrame(Nd.drop(columns="geometry"))
else:
    E = pd.read_csv(a.edges_csv, keep_default_na=False, low_memory=False)
    Nd = pd.read_csv(a.nodes_csv, keep_default_na=False)
E = E[E["highway"] == "motorway"].reset_index(drop=True)
for c in ("ref", "routes"):
    E[c] = E[c].fillna("").astype(str)
Nd = Nd.set_index("osmid")

to_m = Transformer.from_crs("EPSG:4326", "EPSG:3310", always_xy=True)   # California Albers (m)
ax, ay = to_m.transform(Nd.loc[E.u, "x"].values, Nd.loc[E.u, "y"].values)
bx, by = to_m.transform(Nd.loc[E.v, "x"].values, Nd.loc[E.v, "y"].values)
dx, dy = bx - ax, by - ay
L2 = dx * dx + dy * dy
L2[L2 == 0] = 1e-9
route_txt = (E["ref"] + " " + E["routes"]).str.strip().values
has_route = route_txt != ""
print(f"motorway 선분 {len(E):,}개")

# ── PeMS(LargeST) 노드 + 진행 방향 ────────────────────────────────
P = pd.read_csv(a.pems, sep="\t")
L = pd.read_csv(a.largest)
S = P[(P["Type"] == "ML") & P["ID"].isin(set(L.loc[L["District"] == 7, "ID"]))].copy()
S = S.dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)
S["px"], S["py"] = to_m.transform(S["Longitude"].values, S["Latitude"].values)
S["tx"], S["ty"], S["group_size"] = 0.0, 0.0, 0
for (f, d), g in S.groupby(["Fwy", "Dir"]):
    g = g.sort_values("Abs_PM", ascending=d in "NE")
    idx = list(g.index)
    for k, i in enumerate(idx):
        p, n = idx[max(k - 1, 0)], idx[min(k + 1, len(idx) - 1)]
        S.loc[i, ["tx", "ty", "group_size"]] = [S.px[n] - S.px[p], S.py[n] - S.py[p], len(idx)]
print(f"LargeST ML 노드 {len(S):,}개")

# ── 정렬 ─────────────────────────────────────────────────────────
rows = []
for r in S.itertuples():
    t = np.clip(((r.px - ax) * dx + (r.py - ay) * dy) / L2, 0, 1)
    qx, qy = ax + t * dx, ay + t * dy
    dist = np.hypot(r.px - qx, r.py - qy)
    order = np.argsort(dist, kind="stable")

    pat = re.compile(rf"(?<!\d){int(r.Fwy)}(?!\d)")
    no_dir = (r.tx == 0 and r.ty == 0)          # 같은 Fwy·Dir 센서가 1개뿐 → 진행 방향 없음
    skip_dir = skip_route = 0
    chosen = None
    for j in order:
        if not no_dir and dx[j] * r.tx + dy[j] * r.ty <= 0:
            skip_dir += 1
            continue
        if has_route[j] and not pat.search(route_txt[j]):
            skip_route += 1
            continue
        chosen = j
        break

    j0 = order[0]
    rec = dict(ID=r.ID, Fwy=r.Fwy, Dir=r.Dir, Abs_PM=r.Abs_PM, Lanes=r.Lanes, Name=r.Name,
               lat=r.Latitude, lng=r.Longitude, group_size=r.group_size, no_direction=no_dir,
               nearest_d=round(float(dist[j0]), 2), nearest_way=int(E.osmid[j0]), nearest_ref=E.ref[j0],
               skipped_direction=skip_dir, skipped_route=skip_route)
    if chosen is not None:
        j = chosen
        flon, flat = to_m.transform(qx[j], qy[j], direction="INVERSE")
        rec.update(way_id=int(E.osmid[j]), u=int(E.u[j]), v=int(E.v[j]), ref=E.ref[j], routes=E.routes[j],
                   t=round(float(t[j]), 4), foot_lng=round(flon, 7), foot_lat=round(flat, 7),
                   distance=round(float(dist[j]), 2),
                   seg_bearing=round(float((np.degrees(np.arctan2(dx[j], dy[j])) + 360) % 360), 1))
    rows.append(rec)

R = pd.DataFrame(rows)
R.to_csv(a.out, index=False, encoding="utf-8-sig")
print(f"저장: {a.out}  (정렬 {R['distance'].notna().sum():,} / {len(R):,})")
