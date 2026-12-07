"""LargeST D7 ca_rn_adj vs R0 인접행렬 비교.
사용: python compare_largest_r0.py osm_d7/adj_r0_absorb_nolimit"""
import sys, json
import numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "osm_d7/adj_r0_absorb_nolimit"
SIG = 4458.0
A = np.load("ca_rn_adj.npy", mmap_mode="r")
m = pd.read_csv("ca_meta.csv"); d = m[m.District == 7].sort_values("ID2").reset_index(drop=True)
order = pd.read_csv(f"{R}/node_order.csv")
assert (order.ID.values == d.ID.values).all(), "노드 순서 불일치"
L = np.array(A[np.ix_(d.ID2.values, d.ID2.values)]); n = len(L); eye = np.eye(n, dtype=bool)
W = np.load(f"{R}/adj_r0_largest.npy"); Dp = np.load(f"{R}/dist_r0_physical.npy"); Dr = np.load(f"{R}/dist_r0_largest.npy")
eL = (L > 0) & ~eye; eW = (W > 0) & ~eye; eP = np.isfinite(Dp) & ~eye
fb = d.Fwy.str.split("-").str[0].values; dr = d.Direction.values
same_r = fb[:, None] == fb[None]; same_d = dr[:, None] == dr[None]
cat = np.where(same_r & same_d, "same_dir", np.where(same_r, "opp_dir", "other_route"))
def inv(w): return SIG * np.sqrt(-np.log(np.clip(w, 1e-12, 1)))
out = {"nodes": int(n), "largest_edges": int(eL.sum()), "r0_replica_edges": int(eW.sum()), "r0_physical_edges": int(eP.sum())}
both = eL & eW
out["replica"] = dict(common=int(both.sum()), only_largest=int((eL & ~eW).sum()), only_r0=int((eW & ~eL).sum()),
                      jaccard=round(float(both.sum() / (eL | eW).sum()), 3),
                      w_corr=round(float(np.corrcoef(L[both], W[both])[0, 1]), 3))
dl, dw = inv(L[both]), Dr[both]
out["replica"]["dist_common"] = dict(largest_med=round(float(np.median(dl))), r0_med=round(float(np.median(dw))),
    abs_diff_med=round(float(np.median(np.abs(dl - dw)))), within_10pct=round(float(np.mean(np.abs(dl - dw) <= 0.1 * np.maximum(dl, 1))), 3))
rows = []
for c in ["same_dir", "opp_dir", "other_route"]:
    k = cat == c
    rows.append(dict(category=c, largest=int((eL & k).sum()), r0=int((eW & k).sum()), common=int((both & k).sum()),
                     only_largest=int((eL & ~eW & k).sum()), only_r0=int((eW & ~eL & k).sum()),
                     largest_w_med=round(float(np.median(L[eL & k])), 3), r0_w_med=round(float(np.median(W[eW & k])), 3) if (eW & k).any() else None))
out["replica_by_category"] = rows
# only-largest 원인
oL = eL & ~eW
out["only_largest_reason"] = dict(r0_no_path=int((oL & ~np.isfinite(Dr)).sum()),
                                  r0_path_too_long=int((oL & np.isfinite(Dr)).sum()))
# 물리판
out["physical"] = dict(in_largest=int((eP & eL).sum()), not_in_largest=int((eP & ~eL).sum()),
                       ratio=round(float((eP & eL).sum() / eP.sum()), 3),
                       largest_w_med_on_physical=round(float(np.median(L[eP & eL])), 3))
pc = []
for c in ["same_dir", "opp_dir", "other_route"]:
    k = cat == c; pc.append(dict(category=c, physical=int((eP & k).sum()), in_largest=int((eP & eL & k).sum())))
out["physical_by_category"] = pc
# LargeST 이상 엣지 (findings 02): 반대 방향인데 역산 거리 < 1 km
inv_L = np.where(eL, inv(L), np.inf)
anom = eL & (cat == "opp_dir") & (inv_L < 1000)
out["largest_opp_dir_lt1km"] = dict(n=int(anom.sum()), in_r0_replica=int((anom & eW).sum()))
# 엣지 목록 저장
i, j = np.nonzero(eL | eW | eP)
t = pd.DataFrame(dict(ID_i=d.ID.values[i], ID_j=d.ID.values[j], Fwy_i=d.Fwy.values[i], Fwy_j=d.Fwy.values[j], category=cat[i, j],
     in_largest=eL[i, j], in_r0_replica=eW[i, j], in_r0_physical=eP[i, j],
     w_largest=L[i, j].round(4), w_r0=W[i, j].round(4), dist_largest_inv=np.where(eL[i, j], inv(L[i, j]), np.nan).round(0),
     dist_r0=np.where(np.isfinite(Dr[i, j]), Dr[i, j], np.nan).round(0), dist_r0_phys=np.where(eP[i, j], Dp[i, j], np.nan).round(0)))
t.to_csv(f"{R}/compare_largest_edges.csv", index=False)
# 노드별 불일치
nd = pd.DataFrame(dict(ID=d.ID, Fwy=d.Fwy, deg_largest=eL.sum(1), deg_r0=eW.sum(1), only_largest=oL.sum(1), only_r0=(eW & ~eL).sum(1)))
nd.to_csv(f"{R}/compare_largest_nodes.csv", index=False)
out["node_jaccard_median"] = round(float(np.median([(eL[k] & eW[k]).sum() / max((eL[k] | eW[k]).sum(), 1) for k in range(n)])), 3)
json.dump(out, open(f"{R}/compare_largest.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
