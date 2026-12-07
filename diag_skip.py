"""물리 연결(absorb, 제한 없음)에서 센서를 건너뛴 엣지 찾기 + 이유 분류"""
import sys, json
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import LineString, Point
from shapely import STRtree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
sys.argv = ["x", "--meta", "ca_meta.csv", "--gpkg", "osm_d7/d7_graph_210101.gpkg", "--edge-layer", "edges", "--route-cols", "ref,routes", "--mode", "absorb"]
import build_adj_r0 as B
args = B.parse_args(); OUT = "osm_d7/adj_r0_absorb_nolimit"
sensors = B.load_sensors(args.meta, 7)
e, seg, osm_id, way_col = B.load_segments(args)
al = B.align(sensors, seg)
G, sn = B.build_graph(seg, al, "absorb")
n = G.shape[0]
# 노드 좌표 (합쳐진 노드는 대표 원래 노드 좌표)
xy = np.full((n, 2), np.nan)
xy[seg.a.values] = seg[["ax", "ay"]].values; xy[seg.b.values] = seg[["bx", "by"]].values
dsu = B.DSU(int(max(seg.a.max(), seg.b.max())) + 1)
for r in al.itertuples(index=False): dsu.union(r.a, r.b)
root = np.array([dsu.find(i) for i in range(len(dsu.p))])
for r in al.itertuples(index=False):  # 센서 노드는 투영점 좌표로
    xy[root[r.a]] = (r.proj_x, r.proj_y)
# H: 센서 노드 out-edge 끊고 복사 노드
uniq = np.unique(sn); pos = {u: i for i, u in enumerate(uniq)}
keep = np.ones(n, bool); keep[uniq] = False
Gc = G.tocoo(); m = keep[Gc.row]
rows, cols, data = [Gc.row[m]], [Gc.col[m]], [Gc.data[m]]
for i, u in enumerate(uniq):
    s, t = G.indptr[u], G.indptr[u + 1]
    rows.append(np.full(t - s, n + i)); cols.append(G.indices[s:t]); data.append(G.data[s:t])
H = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n + len(uniq),) * 2)
xyH = np.vstack([xy, xy[uniq]])
D, P = dijkstra(H, directed=True, indices=n + np.arange(len(uniq)), return_predecessors=True)
Dp = np.load(f"{OUT}/dist_r0_physical.npy")
pmt = pd.read_csv("d07_text_meta_2021_03_27.txt", sep="\t", usecols=["ID", "Abs_PM"]); pm = dict(zip(pmt.ID, pmt.Abs_PM))
S = sensors.copy(); S["PM"] = S.ID.map(pm); S["node"] = sn
diffv1 = set(pd.read_csv("osm_d7/adj_r0_split/r0_vs_v1_diff.csv").ID)
alr = pd.read_csv(f"{OUT}/align_r0.csv").set_index("ID")
pts = [Point(x, y) for x, y in zip(S.x, S.y)]; tree = STRtree(pts)
res = []
I, J = np.nonzero(np.isfinite(Dp)); 
for i, j in zip(I, J):
    if i == j or sn[i] == sn[j]: continue
    k = pos[sn[i]]; cur = sn[j]; path = [cur]
    while cur != n + k and cur >= 0:
        cur = P[k, cur]; path.append(cur)
    path = path[::-1]
    line = LineString(xyH[path]) if len(path) > 1 else None
    # (1) 경로 근처 센서
    near = []
    if line is not None and line.length > 0:
        for q in tree.query(line, predicate="dwithin", distance=20):
            if sn[q] in (sn[i], sn[j]): continue
            near.append(int(q))
    # (2) 같은 노선·방향 PM 사이 센서
    between = []
    if S.Fwy[i] == S.Fwy[j] and not np.isnan(S.PM[i]) and not np.isnan(S.PM[j]):
        lo, hi = sorted([S.PM[i], S.PM[j]])
        cand = S[(S.Fwy == S.Fwy[i]) & (S.PM > lo) & (S.PM < hi) & (S.node != sn[i]) & (S.node != sn[j])]
        between = cand.index.tolist()
    skipped = sorted(set(near) | set(between))
    if not skipped: continue
    for q in skipped:
        on_path = sn[q] in set(path)
        dline = float(line.distance(pts[q])) if line is not None else np.nan
        r = alr.loc[S.ID[q]]
        reason = ("반대차도_align(v1과 다름)" if S.ID[q] in diffv1 else
                  "HOV·유료 way" if str(r.get("osm_hov")) not in ("nan", "None", "") or str(r.get("osm_toll")) not in ("nan", "None", "") else
                  ("경로가 센서 옆을 지나감(평행 차도/다른 way)" if dline <= 20 else "센서가 경로에서 멂(다른 경로로 우회)"))
        if S.Fwy[q] != S.Fwy[i] and q in near and q not in between:
            reason = "다른 노선 센서가 근처(교차·고가)" if S.Fwy[q].split("-")[0] != S.Fwy[i].split("-")[0] else ("반대 방향 센서가 근처" if reason.startswith("경로가") else reason)
        res.append(dict(ID_i=S.ID[i], Fwy_i=S.Fwy[i], PM_i=S.PM[i], ID_j=S.ID[j], Fwy_j=S.Fwy[j], PM_j=S.PM[j], path_m=round(float(Dp[i, j])),
                        skipped=S.ID[q], Fwy_k=S.Fwy[q], PM_k=S.PM[q], 기준=("PM사이+경로근처" if q in near and q in between else "PM사이" if q in between else "경로근처"),
                        k_경로거리_m=round(dline, 1), k_align_way=str(r.get("osm_osmid")), k_align_ref=str(r.get("osm_ref")), k_align_m=round(float(r.dist_m), 1), 이유=reason))
df = pd.DataFrame(res); df.to_csv(f"{OUT}/skip_edges.csv", index=False, encoding="utf-8-sig")
edges = df.groupby(["ID_i", "ID_j"]).size()
print("건너뛴 엣지", len(edges), "/ 전체", int(np.isfinite(Dp).sum()))
same = df[(df.Fwy_k == df.Fwy_i) & (df.Fwy_i == df.Fwy_j)]
print("같은 노선·방향 센서를 건너뛴 엣지", same.groupby(["ID_i", "ID_j"]).ngroups, "건너뛴 센서 수", same.skipped.nunique())
print(df.drop_duplicates(["ID_i","ID_j","skipped"]).groupby(["기준","이유"]).size().to_string())
print(same.drop_duplicates("skipped").이유.value_counts().to_string())
