"""
LargeST D7 ML 노드가 OSM motorway 위에 있는지 확인.

    python check_ml_motorway.py --gpkg osm_d7/d7_graph_210101.gpkg --largest ca_meta.csv --out osm_d7
    (ca_meta.csv가 없으면 --pems d07_text_meta_2021_03_27.txt 로 PeMS ML 전체를 검사)

센서마다 거리 3가지 (m, EPSG:3310 California Albers):
  d_motorway      가장 가까운 motorway 엣지
  d_motorway_ref  ref/노선 번호가 센서 Fwy와 같은 motorway 엣지
  d_any           모든 등급 중 가장 가까운 엣지 (+ 그 엣지의 highway, ref)
출력: ml_vs_motorway_{tag}.csv, 화면 요약
"""
import argparse
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--gpkg", required=True)
ap.add_argument("--largest", help="LargeST ca_meta.csv")
ap.add_argument("--pems", help="PeMS d07_text_meta_*.txt (--largest 없을 때)")
ap.add_argument("--out", default="osm_d7")
a = ap.parse_args()
CRS = "EPSG:3310"

# ── 센서 ──
if a.largest:
    m = pd.read_csv(a.largest)
    m = m[m["District"] == 7].copy()
    m["fwy_num"] = m["Fwy"].str.extract(r"(\d+)")[0].astype(int)
    m["dir"] = m["Fwy"].str.extract(r"-([NSEW])$")[0]
    m = m.rename(columns={"Lat": "lat", "Lng": "lng"})
    src = "LargeST"
else:
    m = pd.read_csv(a.pems, sep="\t")
    m = m[m["Type"] == "ML"].dropna(subset=["Latitude", "Longitude"]).copy()
    m["fwy_num"], m["dir"] = m["Fwy"].astype(int), m["Dir"]
    m = m.rename(columns={"Latitude": "lat", "Longitude": "lng"})
    src = "PeMS ML"
S = gpd.GeoDataFrame(m[["ID", "fwy_num", "dir", "lat", "lng"]],
                     geometry=gpd.points_from_xy(m["lng"], m["lat"]), crs="EPSG:4326").to_crs(CRS)
print(f"{src} 센서 {len(S):,}개")

# ── OSM 엣지 ──
E = gpd.read_file(a.gpkg, layer="edges",
                  columns=["highway", "ref", "routes", "osmid", "u", "v"]).to_crs(CRS)
for c in ("ref", "routes"):
    E[c] = E[c].fillna("")
print(f"OSM 엣지 {len(E):,}개")
MW = E[E["highway"] == "motorway"].copy()


def nearest(points, lines, prefix, cols=("highway", "ref", "osmid")):
    j = gpd.sjoin_nearest(points[["geometry"]], lines[list(cols) + ["geometry"]],
                          how="left", distance_col=f"d_{prefix}")
    j = j[~j.index.duplicated(keep="first")]
    return j.drop(columns=["geometry", "index_right"]).add_prefix(f"{prefix}_") \
            .rename(columns={f"{prefix}_d_{prefix}": f"d_{prefix}"})


R = S.drop(columns="geometry").copy()
R = R.join(nearest(S, MW, "motorway"))
R = R.join(nearest(S, E, "any"))

# 같은 노선 번호 motorway: Fwy 번호별로 해당 엣지만 골라서 최근접
ref_d = pd.Series(np.inf, index=S.index)
for num, grp in S.groupby("fwy_num"):
    pat = re.compile(rf"(?<!\d){num}(?!\d)")
    sub = MW[MW["ref"].str.contains(pat) | MW["routes"].str.contains(pat)]
    if len(sub):
        j = gpd.sjoin_nearest(grp[["geometry"]], sub[["geometry"]], distance_col="d")
        j = j[~j.index.duplicated(keep="first")]
        ref_d.loc[j.index] = j["d"]
R["d_motorway_ref"] = ref_d

# ── 요약 ──
bins = [0, 10, 20, 50, 100, 250, np.inf]
labels = ["≤10m", "10–20", "20–50", "50–100", "100–250", ">250m"]
summ = pd.DataFrame({c: pd.cut(R[c], bins, labels=labels, include_lowest=True)
                       .value_counts().reindex(labels)
                     for c in ("d_motorway", "d_motorway_ref", "d_any")})
print("\n거리 분포 (센서 수)")
print(summ.to_string())

print("\n가장 가까운 엣지 등급 (d_any 기준)")
print(R["any_highway"].value_counts().to_string())

far = R[(R["d_motorway_ref"] > 50)].sort_values("d_motorway_ref", ascending=False)
print(f"\n같은 노선 motorway에서 50 m 넘게 떨어진 센서 {len(far)}개 — 노선별")
if len(far):
    print(far.groupby(["fwy_num", "dir"]).size().rename("n").to_string())
    print("\n상위 20개")
    print(far[["ID", "fwy_num", "dir", "d_motorway_ref", "d_motorway", "motorway_ref",
               "d_any", "any_highway", "any_ref"]].head(20).round(1).to_string(index=False))

tag = re.search(r"(\d{6}|test)", Path(a.gpkg).name)
out = Path(a.out) / f"ml_vs_motorway_{tag.group(1) if tag else 'x'}.csv"
R.round(2).to_csv(out, index=False)
print(f"\n저장: {out}")
