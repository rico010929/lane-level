"""완전 다름 노드(R0 연결 있음, LargeST와 겹침 0) uMap 레이어 생성"""
import json, sys
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Point, LineString
R = "osm_d7/adj_r0_absorb_nolimit"; OUT = "osm_d7/umap/diff20"; import os; os.makedirs(OUT, exist_ok=True)
nm = pd.read_csv(f"{R}/node_match_largest.csv")
tg = nm[(nm.physical_out_class == "완전_다름") & (nm.physical_out_r0 > 0)].ID.tolist()
print("targets", len(tg))
m = pd.read_csv("ca_meta.csv"); d = m[m.District == 7].sort_values("ID2").reset_index(drop=True)
pos = {i: k for k, i in enumerate(d.ID)}
A = np.load("ca_rn_adj.npy", mmap_mode="r"); L = np.array(A[np.ix_(d.ID2.values, d.ID2.values)])
Dp = np.load(f"{R}/dist_r0_physical.npy")
al = pd.read_csv(f"{R}/align_r0.csv").set_index("ID")
pmt = pd.read_csv("d07_text_meta_2021_03_27.txt", sep="\t", usecols=["ID", "Abs_PM"]); pm = dict(zip(pmt.ID, pmt.Abs_PM))
to4326 = lambda xs, ys: gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=3310).to_crs(4326)
pp = to4326(al.proj_x, al.proj_y); al["plng"], al["plat"] = pp.x.values, pp.y.values
ll = {r.ID: (r.Lng, r.Lat) for r in d.itertuples()}
fb = d.Fwy.str.split("-").str[0].values; dr = d.Direction.values
def cat(i, j):
    return "같은 노선·방향" if fb[i] == fb[j] and dr[i] == dr[j] else ("같은 노선·반대 방향" if fb[i] == fb[j] else "다른 노선")
def updown(a, b):
    if d.Fwy[pos[a]] != d.Fwy[pos[b]] or a not in pm or b not in pm: return ""
    inc = d.Fwy[pos[a]][-1] in "NE"; return "하류" if (pm[b] > pm[a]) == inc else "상류"
def fc(feats): return {"type": "FeatureCollection", "features": feats}
def F(geom, **p): return {"type": "Feature", "geometry": geom.__geo_interface__, "properties": p}
L1, L2, L4, L5, nbr = [], [], [], [], set()
summary = []
for t in tg:
    i = pos[t]; r = al.loc[t]
    L1.append(F(Point(ll[t]), name=f"{t} {d.Fwy[i]}", ID=t, Fwy=d.Fwy[i], PM=pm.get(t), 역할="대상"))
    L2.append(F(Point(r.plng, r.plat), name=f"{t} align", ID=t, 거리_m=round(r.dist_m, 1), osm_ref=str(r.get("osm_ref")),
                way=str(r.get("osm_osmid")), 합쳐진센서수=int(r.shared_node_n)))
    L2.append(F(LineString([ll[t], (r.plng, r.plat)]), name=f"{t} → align", ID=t))
    ours = [j for j in np.nonzero(np.isfinite(Dp[i]))[0] if j != i]
    for j in ours:
        o = d.ID[j]; nbr.add(o)
        L4.append(F(LineString([ll[t], ll[o]]), name=f"{t}→{o} R0", 출발=t, 도착=o, 도착_Fwy=d.Fwy[j], 경로_m=round(float(Dp[i, j])),
                    LargeST_w=round(float(L[i, j]), 3), 범주=cat(i, j), 상하류=updown(t, o)))
    lj = [j for j in np.nonzero(L[i] > 0)[0] if j != i]
    lj = sorted(lj, key=lambda j: -L[i, j])
    for rank, j in enumerate(lj, 1):
        o = d.ID[j]; nbr.add(o)
        L5.append(F(LineString([ll[t], ll[o]]), name=f"{t}→{o} w={L[i, j]:.2f}", 출발=t, 도착=o, 도착_Fwy=d.Fwy[j],
                    w=round(float(L[i, j]), 3), 순위=rank, 역산거리_m=round(4458 * np.sqrt(-np.log(L[i, j]))), 범주=cat(i, j), 상하류=updown(t, o)))
    best = [(d.ID[j], d.Fwy[j], round(float(L[i, j]), 2), cat(i, j), updown(t, d.ID[j])) for j in lj[:3]]
    summary.append(dict(ID=t, Fwy=d.Fwy[i], PM=pm.get(t), align_m=round(r.dist_m, 1), 합침=int(r.shared_node_n),
                        R0_하류=";".join(f"{d.ID[j]}({d.Fwy[j]},{updown(t, d.ID[j])},{Dp[i, j]:.0f}m)" for j in ours),
                        LargeST_수=len(lj), LargeST_top3=";".join(f"{a}({b},{e},w={c})" for a, b, c, _, e in best)))
for o in sorted(nbr - set(tg)):
    j = pos[o]; L1.append(F(Point(ll[o]), name=f"{o} {d.Fwy[j]}", ID=o, Fwy=d.Fwy[j], PM=pm.get(o), 역할="연결 노드"))
# OSM 노드 (대상 주변 300 m)
nodes = gpd.read_file("osm_d7/d7_graph_210101.gpkg", layer="nodes").to_crs(3310)
tp = gpd.GeoSeries(gpd.points_from_xy(d.set_index("ID").loc[tg].Lng, d.set_index("ID").loc[tg].Lat), crs=4326).to_crs(3310)
buf = tp.buffer(300).union_all()
e = gpd.read_file("osm_d7/d7_graph_210101.gpkg", layer="edges", columns=["u", "v", "highway"], bbox=tuple(gpd.GeoSeries([buf], crs=3310).to_crs(4326).total_bounds))
e = e[e.highway.astype(str).str.contains("motorway")]
ids = set(e.u) | set(e.v)
nn = nodes[nodes.osmid.isin(ids) & nodes.within(buf)].to_crs(4326)
L3 = [F(g, name=str(o), osmid=str(o), highway=str(h) if h is not None else "", 종류=("junction" if str(h) == "motorway_junction" else "node"))
      for o, h, g in zip(nn.osmid, nn.highway, nn.geometry)]
for fn, fs in [("1_largest_sensors", L1), ("2_r0_align", L2), ("3_osm_nodes", L3), ("4_r0_connections", L4), ("5_largest_connections", L5)]:
    json.dump(fc(fs), open(f"{OUT}/{fn}.geojson", "w", encoding="utf-8"), ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(fn, len(fs))
pd.DataFrame(summary).to_csv(f"{OUT}/diff20_summary.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(summary).to_string(index=False))
