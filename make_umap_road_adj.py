"""road-level 인접행렬 uMap 레이어 3개: 전체 노드 / DFS 물리 인접행렬 / LargeST 인접행렬 (D7 ML 1,859)"""
import json, sys, os
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "osm_d7/umap/road_adj")
R = os.path.join(ROOT, "osm_d7/adj_r0_split")
os.makedirs(OUT, exist_ok=True)

meta = pd.read_csv(os.path.join(ROOT, "ca_meta.csv"))
d = meta[meta.District == 7].set_index("ID")
order = pd.read_csv(f"{R}/node_order.csv")
al = pd.read_csv(f"{R}/align_r0.csv").set_index("ID")
pm = pd.read_csv(os.path.join(ROOT, "d07_text_meta_2021_03_27.txt"), sep="\t").set_index("ID")
phys = pd.read_csv(f"{R}/edges_r0_physical.csv")
cmp_ = pd.read_csv(f"{R}/compare_largest_edges.csv")
lg = cmp_[cmp_.in_largest].copy()

ll = {i: [round(float(d.Lng[i]), 7), round(float(d.Lat[i]), 7)] for i in order.ID}
outdeg = phys.groupby("ID_i").size(); indeg = phys.groupby("ID_j").size()
lg_out = lg.groupby("ID_i").size()

def fc(fs): return {"type": "FeatureCollection", "features": fs}
def pt(i, props, opt): return {"type": "Feature", "geometry": {"type": "Point", "coordinates": ll[i]}, "properties": {**props, "_umap_options": opt}}
def ln(i, j, props, opt): return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [ll[i], ll[j]]}, "properties": {**props, "_umap_options": opt}}
def num(x, nd=None):
    if pd.isna(x): return None
    return round(float(x), nd) if nd is not None else int(x)

# 1. 전체 노드
DIR_COLOR = {"N": "#1f77b4", "S": "#ff7f0e", "E": "#2ca02c", "W": "#d62728"}
L1 = []
for r in order.itertuples():
    i = r.ID; a = al.loc[i]
    o, n_in = int(outdeg.get(i, 0)), int(indeg.get(i, 0))
    note = "하류 없음" if o == 0 else ("상류 없음" if n_in == 0 else "")
    L1.append(pt(i, {"name": f"{i} {r.Fwy}", "ID": int(i), "ID2": int(r.ID2), "Fwy": r.Fwy, "Direction": r.Direction,
                     "Lanes": num(d.Lanes[i]), "Abs_PM": num(pm.Abs_PM.get(i), 3), "Name": str(pm.Name.get(i, "")),
                     "align_dist_m": num(a.dist_m, 2), "osm_ref": str(a.osm_ref), "osm_way": str(a.osm_osmid),
                     "osm_lanes": "" if pd.isna(a.osm_lanes) else str(a.osm_lanes).removesuffix(".0"), "DFS_out": o, "DFS_in": n_in, "LargeST_out": int(lg_out.get(i, 0)), "비고": note},
                 {"color": "#1f77b4", "iconClass": "Circle", "weight": 4}))

# 2. DFS 물리 인접행렬
CAT = {"same_route_same_dir": ("같은 노선·방향", "#2ca02c"), "other_route": ("다른 노선", "#1f77b4"),
       "same_route_opp_dir": ("반대 방향", "#d62728"), "same_dir": ("같은 노선·방향", "#2ca02c"), "opp_dir": ("반대 방향", "#d62728")}
inL = set(zip(lg.ID_i, lg.ID_j)); wL = dict(zip(zip(lg.ID_i, lg.ID_j), lg.w_largest))
L2 = []
for r in phys.itertuples():
    c, col = CAT[r.category]; k = (r.ID_i, r.ID_j)
    L2.append(ln(r.ID_i, r.ID_j, {"name": f"{r.ID_i}→{r.ID_j}", "from_ID": int(r.ID_i), "to_ID": int(r.ID_j), "from_Fwy": r.Fwy_i, "to_Fwy": r.Fwy_j,
                                  "범주": c, "path_m": round(r.path_m), "straight_m": round(r.straight_m),
                                  "in_LargeST": k in inL, "LargeST_w": num(wL.get(k), 3)},
                 {"color": col, "weight": 3, "opacity": 0.9, "dashArray": "" if k in inL else "6,4"}))

# 3. LargeST 인접행렬 (가중치 순으로 그려 강한 엣지가 위에)
def wcol(w): return "#08306b" if w >= 0.75 else "#2171b5" if w >= 0.5 else "#6baed6" if w >= 0.25 else "#c6dbef"
lg = lg.sort_values("w_largest")
L3 = []
for r in lg.itertuples():
    c, _ = CAT[r.category]; w = float(r.w_largest)
    L3.append(ln(r.ID_i, r.ID_j, {"name": f"{r.ID_i}→{r.ID_j} w={w:.2f}", "from_ID": int(r.ID_i), "to_ID": int(r.ID_j),
                                  "from_Fwy": r.Fwy_i, "to_Fwy": r.Fwy_j, "범주": c, "w": round(w, 3),
                                  "dist_m": num(r.dist_largest_inv), "in_DFS": bool(r.in_r0_physical)},
                 {"color": wcol(w), "weight": 1 + 2 * w, "opacity": 0.25 + 0.6 * w}))

for fn, fs in [("1_nodes", L1), ("2_dfs_adj", L2), ("3_largest_adj", L3)]:
    p = os.path.join(OUT, f"{fn}.geojson")
    json.dump(fc(fs), open(p, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(fn, len(fs), f"{os.path.getsize(p)/1e6:.1f} MB")
