"""LargeST 인접행렬을 정답으로 보고 노드별 이웃 집합 비교.
분류: 일치 / 초과(LargeST 전부 포함 + 추가) / 부족(일부만, 추가 없음) / 부분(겹침 + 누락 + 추가) / 완전 다름(겹침 0)
사용: python node_match_largest.py osm_d7/adj_r0_absorb_nolimit"""
import sys, json
import numpy as np, pandas as pd
R = sys.argv[1]
A = np.load("ca_rn_adj.npy", mmap_mode="r")
m = pd.read_csv("ca_meta.csv"); d = m[m.District == 7].sort_values("ID2").reset_index(drop=True)
assert (pd.read_csv(f"{R}/node_order.csv").ID.values == d.ID.values).all()
n = len(d); eye = np.eye(n, dtype=bool)
L = (np.array(A[np.ix_(d.ID2.values, d.ID2.values)]) > 0) & ~eye
mats = {"physical": np.isfinite(np.load(f"{R}/dist_r0_physical.npy")) & ~eye}
def classify(G, T):
    inter = (G & T).sum(1); g = G.sum(1); t = T.sum(1)
    miss = t - inter; extra = g - inter
    lab = np.select([(g == 0) & (t == 0), (miss == 0) & (extra == 0), (miss == 0) & (extra > 0),
                     (inter > 0) & (miss > 0) & (extra == 0), (inter > 0) & (miss > 0) & (extra > 0)],
                    ["둘다_없음", "일치", "초과", "부족", "부분"], "완전_다름")
    return lab, inter, miss, extra, g, t
out = {}; rows = pd.DataFrame(dict(ID=d.ID, Fwy=d.Fwy))
for name, G in mats.items():
    for side, (GG, TT) in {"out": (G, L), "in": (G.T, L.T)}.items():
        lab, inter, miss, extra, g, t = classify(GG, TT)
        k = f"{name}_{side}"
        rows[f"{k}_class"] = lab; rows[f"{k}_largest"] = t; rows[f"{k}_r0"] = g; rows[f"{k}_common"] = inter
        s = pd.Series(lab).value_counts()
        out[k] = {c: int(s.get(c, 0)) for c in ["일치", "초과", "부족", "부분", "완전_다름", "둘다_없음"]}
        out[k]["recall_median"] = round(float(np.median(inter[t > 0] / t[t > 0])), 3)
        out[k]["precision_median"] = round(float(np.median(inter[g > 0] / g[g > 0])), 3)
        # 완전 다름 중 R0가 비었는지
        out[k]["완전_다름_중_R0없음"] = int(((lab == "완전_다름") & (g == 0)).sum())
        out[k]["완전_다름_중_LargeST없음"] = int(((lab == "완전_다름") & (t == 0)).sum())
rows.to_csv(f"{R}/node_match_largest.csv", index=False)
json.dump(out, open(f"{R}/node_match_largest.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
