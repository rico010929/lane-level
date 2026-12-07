"""lane-level 인접행렬 기본판 (보정 전)
노드: (센서 s, 차로 k), k = 1..L_s (L_s = LargeST/PeMS Lanes, 1 = 가장 왼쪽 차로)
엣지:
  lateral       같은 센서 안 인접 차로 k <-> k+1 (양방향)
  longitudinal  DFS 물리 엣지 i -> j 마다 차로 매핑
      mode=left  : 왼쪽 정렬. k -> k (k <= min). 늘면 i의 맨 오른쪽 차로 -> j의 새 차로들, 줄면 i의 남는 차로들 -> j의 맨 오른쪽 차로
      mode=prop  : 비례 매핑. 차로를 폭 [ (k-1)/L, k/L ] 구간으로 보고 겹치면 연결
사용: python build_lane_adj.py <Lane 경로> [left|prop]
"""
import os, sys, json
import numpy as np, pandas as pd
import scipy.sparse as sp

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
MODE = sys.argv[2] if len(sys.argv) > 2 else "left"
R = os.path.join(ROOT, "osm_d7/adj_r0_split")
OUT = os.path.join(ROOT, f"osm_d7/lane_adj_{MODE}")
os.makedirs(OUT, exist_ok=True)

meta = pd.read_csv(os.path.join(ROOT, "ca_meta.csv")).set_index("ID")
order = pd.read_csv(f"{R}/node_order.csv")
phys = pd.read_csv(f"{R}/edges_r0_physical.csv")

# 노드
rows, idx = [], {}
for r in order.itertuples():
    L = int(meta.Lanes[r.ID])
    for k in range(1, L + 1):
        idx[(r.ID, k)] = len(rows)
        rows.append(dict(lane_idx=len(rows), ID=r.ID, ID2_sensor=r.ID2, sensor_idx=r.Index, lane=k, Lanes=L, Fwy=r.Fwy, Direction=r.Direction))
nodes = pd.DataFrame(rows)

def lane_map(Li, Lj, mode):
    if mode == "left":
        pairs = [(k, k) for k in range(1, min(Li, Lj) + 1)]
        if Lj > Li: pairs += [(Li, k) for k in range(Li + 1, Lj + 1)]      # 차로 증가: 오른쪽에 추가
        if Li > Lj: pairs += [(k, Lj) for k in range(Lj + 1, Li + 1)]      # 차로 감소: 오른쪽 차로가 합류
        return pairs
    if mode == "prop":
        return [(a, b) for a in range(1, Li + 1) for b in range(1, Lj + 1)
                if min(a / Li, b / Lj) - max((a - 1) / Li, (b - 1) / Lj) > 1e-9]
    raise ValueError(mode)

E = []
for r in order.itertuples():                                            # lateral
    L = int(meta.Lanes[r.ID])
    for k in range(1, L):
        for a, b in [(k, k + 1), (k + 1, k)]:
            E.append(dict(u=idx[(r.ID, a)], v=idx[(r.ID, b)], ID_i=r.ID, lane_i=a, ID_j=r.ID, lane_j=b, type="lateral", category=""))
for r in phys.itertuples():                                             # longitudinal
    Li, Lj = int(meta.Lanes[r.ID_i]), int(meta.Lanes[r.ID_j])
    for a, b in lane_map(Li, Lj, MODE):
        E.append(dict(u=idx[(r.ID_i, a)], v=idx[(r.ID_j, b)], ID_i=r.ID_i, lane_i=a, ID_j=r.ID_j, lane_j=b,
                      type="longitudinal", category=r.category, Li=Li, Lj=Lj, path_m=round(r.path_m)))
edges = pd.DataFrame(E)

N = len(nodes)
A = sp.csr_matrix((np.ones(len(edges), dtype=np.float32), (edges.u, edges.v)), shape=(N, N))
assert A.max() == 1, "중복 엣지"
sp.save_npz(f"{OUT}/adj_lane.npz", A)
nodes.to_csv(f"{OUT}/lane_nodes.csv", index=False)
edges.to_csv(f"{OUT}/lane_edges.csv", index=False)

# 확인 숫자
lon = edges[edges.type == "longitudinal"]
outd = np.asarray((A.multiply(sp.csr_matrix((np.ones(len(lon)), (lon.u, lon.v)), shape=(N, N)))).sum(1)).ravel()
ind = np.asarray(sp.csr_matrix((np.ones(len(lon)), (lon.u, lon.v)), shape=(N, N)).sum(0)).ravel()
sens_out = set(phys.ID_i); sens_in = set(phys.ID_j)
nodes["long_out"] = outd; nodes["long_in"] = ind
summ = dict(
    mode=MODE, sensors=len(order), lane_nodes=N,
    lanes_dist=nodes.groupby("ID").Lanes.first().value_counts().sort_index().to_dict(),
    edges_total=int(A.nnz), lateral=int((edges.type == "lateral").sum()), longitudinal=int(len(lon)),
    longitudinal_by_dL={int(k): int(v) for k, v in (lon.Lj - lon.Li).value_counts().sort_index().items()},
    lane_nodes_no_out_but_sensor_has_out=int(((nodes.long_out == 0) & nodes.ID.isin(sens_out)).sum()),
    lane_nodes_no_in_but_sensor_has_in=int(((nodes.long_in == 0) & nodes.ID.isin(sens_in)).sum()),
    long_out_deg=nodes.long_out.value_counts().sort_index().astype(int).to_dict(),
)
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=2, default=int)
print(json.dumps(summ, indent=2, default=int))
