"""
Geofabrik PBF → PeMS D7 범위 도로 그래프 (단순화 없음 · 모든 태그 · 노선/방향 · 암묵 일방 처리)

사용 예 (Windows PowerShell, Lane 폴더에서):
    pip install osmium pandas networkx geopandas pyogrio
    python build_osm_d7_graph.py --pbf osm_pbf/socal-261016.osm.pbf --meta d07_text_meta_2021_03_27.txt --out osm_d7
    python build_osm_d7_graph.py --pbf osm_pbf/socal-210101.osm.pbf --meta d07_text_meta_2021_03_27.txt --out osm_d7

처리 순서
  1) 메타 → bbox (센서 좌표 min/max + buffer)
  2) PBF 1차: route relation (US:I / US:US / US:CA) → way별 (노선, 방향)
  3) PBF 2차: way (대상 등급 or 노선 소속) → 태그 전부 + 노드 ID
  4) PBF 3차: 필요한 노드만 (IdFilter) → 좌표 + 태그
  5) bbox에 노드가 하나라도 걸치는 way만 남김 (way는 자르지 않음)
  6) 방향 그래프 생성 (단순화 없음, 암묵 일방 처리, 노선 방향 부여)
  7) 저장: graphml / gpkg / ways.csv / routes.csv / meta.json

출력 (--out 폴더, tag = PBF 파일명의 날짜. 예: 261016)
  d7_graph_{tag}.graphml   방향 그래프. load_graph()로 불러오면 타입 변환됨
  d7_graph_{tag}.gpkg      nodes / edges 레이어 (QGIS 확인용)
  d7_ways_{tag}.csv        way별 전체 태그(JSON) + 노선 소속
  d7_routes_{tag}.csv      사용한 route relation 목록
  d7_meta_{tag}.json       범위·필터·통계
"""
import argparse
import collections
import json
import math
import re
import time
from pathlib import Path

import osmium

# ───────────────────────── 설정 ─────────────────────────
ROAD_CLASSES = [
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
]
# 노선 relation에 속하면 등급이 낮아도 포함할 도로 값
ROADLIKE = set(ROAD_CLASSES) | {
    "tertiary", "tertiary_link", "unclassified", "residential", "road", "service",
}
# oneway 태그가 없어도 일방으로 보는 등급 (OSM 관례)
IMPLIED_ONEWAY = {"motorway", "motorway_link"}

ROUTE_NETWORKS = {"US:I": "I", "US:US": "US", "US:CA": "SR"}
CARDINAL = {
    "north": "N", "south": "S", "east": "E", "west": "W",
    "northbound": "N", "southbound": "S", "eastbound": "E", "westbound": "W",
}

# 엣지에 컬럼으로 바로 붙일 태그 (나머지는 ways.csv의 tags_json)
EDGE_TAGS = [
    "highway", "ref", "name", "oneway", "junction", "access",
    "lanes", "lanes:forward", "lanes:backward",
    "turn:lanes", "turn:lanes:forward", "turn:lanes:backward",
    "change:lanes", "hov", "hov:lanes", "hov:lanes:forward", "hov:lanes:backward",
    "destination", "destination:ref", "destination:lanes",
    "maxspeed", "placement", "bridge", "tunnel", "layer", "toll",
]
NODE_TAG_KEYS = {"highway", "ref", "junction", "exit_to", "name", "barrier"}


# ───────────────────────── 유틸 ─────────────────────────
def haversine_m(lon1, lat1, lon2, lat2):
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_bbox(meta_path, buffer_km):
    import pandas as pd
    sep = "\t" if str(meta_path).endswith(".txt") else ","
    m = pd.read_csv(meta_path, sep=sep)
    cols = {c.lower(): c for c in m.columns}
    lat = cols.get("latitude") or cols.get("lat")
    lng = cols.get("longitude") or cols.get("lng") or cols.get("lon")
    if "District" in m.columns:
        m = m[m["District"] == 7]
    n_missing = int(m[lat].isna().sum())
    m = m.dropna(subset=[lat, lng])
    dlat = buffer_km / 111.0
    dlng = buffer_km / (111.0 * math.cos(math.radians(m[lat].mean())))
    bbox = dict(
        south=float(m[lat].min() - dlat), north=float(m[lat].max() + dlat),
        west=float(m[lng].min() - dlng), east=float(m[lng].max() + dlng),
    )
    info = dict(n_sensors=int(len(m)), n_missing_latlon=n_missing)
    if "Type" in m.columns:
        info["type_counts"] = {k: int(v) for k, v in m["Type"].value_counts().items()}
    return bbox, info


def pbf_tag(pbf):
    s = re.search(r"(\d{6})", Path(pbf).name)
    return s.group(1) if s else Path(pbf).stem.split(".")[0]


def pbf_timestamp(pbf):
    try:
        r = osmium.io.Reader(str(pbf), osmium.osm.osm_entity_bits.NOTHING)
        ts = r.header().get("osmosis_replication_timestamp")
        r.close()
        return ts or None
    except Exception:
        return None


def oneway_mode(tags):
    """returns (mode, implied, reversible). mode: fwd | rev | both"""
    ow = tags.get("oneway", "").strip().lower()
    if ow in ("yes", "true", "1"):
        return "fwd", False, False
    if ow in ("-1", "reverse"):
        return "rev", False, False
    if ow in ("reversible", "alternating"):
        return "both", False, True
    if ow == "no":
        return "both", False, False
    if tags.get("junction") in ("roundabout", "circular"):
        return "fwd", True, False
    if tags.get("highway") in IMPLIED_ONEWAY:
        return "fwd", True, False
    return "both", False, False


def edge_route_dirs(memberships, mode, reversed_):
    """
    memberships: [(label, role, rel_direction)]
    반환: ["I-405:N", "SR-2:?"] — '?' 는 노선 소속은 확실하지만 이 엣지의 방향은 모름
    """
    out = []
    for label, role, rdir in memberships:
        role = role.strip().lower()
        rdir_c = CARDINAL.get((rdir or "").strip().lower(), "")
        d = "?"
        if role in CARDINAL:
            # 일방 way: 진행 가능한 방향이 곧 그 role 방향
            # 양방향 way: way 그려진 방향 기준으로 해석 (불확실 → '~' 표시)
            if mode != "both":
                d = CARDINAL[role]
            elif not reversed_:
                d = CARDINAL[role] + "~"
            else:
                continue
        elif role == "forward":
            if reversed_:
                continue
            d = rdir_c or "?"
        elif role == "backward":
            if not reversed_:
                continue
            d = rdir_c or "?"
        elif role == "" and rdir_c and mode != "both":
            d = rdir_c
        out.append(f"{label}:{d}")
    return sorted(set(out))


# ───────────────────────── PBF 읽기 ─────────────────────────
def read_routes(pbf):
    """1차: route relation → way_id → [(label, role, direction)]"""
    way_routes = collections.defaultdict(list)
    rel_rows = []
    fp = osmium.FileProcessor(str(pbf), osmium.osm.RELATION) \
        .with_filter(osmium.filter.TagFilter(("type", "route")))
    for r in fp:
        t = r.tags
        if t.get("route") != "road":
            continue
        net = t.get("network", "")
        if net not in ROUTE_NETWORKS or not t.get("ref"):
            continue
        ref = t.get("ref").strip()
        label = f"{ROUTE_NETWORKS[net]}-{ref}"
        rdir = t.get("direction", "")
        n_way = 0
        for m in r.members:
            if m.type == "w":
                way_routes[m.ref].append((label, m.role, rdir))
                n_way += 1
        rel_rows.append(dict(rel_id=r.id, network=net, ref=ref, label=label,
                             direction=rdir, name=t.get("name", ""), n_way_members=n_way))
    return way_routes, rel_rows


def read_ways(pbf, way_routes, classes):
    """2차: 대상 way → {id: (tags, [node_ids])}"""
    classes = set(classes)
    ways = {}
    fp = osmium.FileProcessor(str(pbf), osmium.osm.WAY) \
        .with_filter(osmium.filter.KeyFilter("highway"))
    for w in fp:
        hw = w.tags.get("highway")
        if w.tags.get("area") == "yes":
            continue
        if hw in classes or (w.id in way_routes and hw in ROADLIKE):
            ways[w.id] = (dict(w.tags), [n.ref for n in w.nodes])
    return ways


def read_nodes(pbf, node_ids):
    """3차: 필요한 노드만 → {id: (lon, lat, tags)}"""
    nodes = {}
    fp = osmium.FileProcessor(str(pbf), osmium.osm.NODE) \
        .with_filter(osmium.filter.IdFilter(node_ids))
    for n in fp:
        if not n.location.valid():
            continue
        tags = {k: v for k, v in n.tags if k in NODE_TAG_KEYS}
        nodes[n.id] = (n.location.lon, n.location.lat, tags)
    return nodes


# ───────────────────────── 그래프 ─────────────────────────
def build_graph(ways, nodes, way_routes, bbox):
    import networkx as nx

    def inside(lon, lat):
        return bbox["west"] <= lon <= bbox["east"] and bbox["south"] <= lat <= bbox["north"]

    G = nx.MultiDiGraph(crs="epsg:4326")
    kept_ways = {}
    n_missing_node_ways = 0
    for wid, (tags, nids) in ways.items():
        pts = [nid for nid in nids if nid in nodes]
        if len(pts) < len(nids):
            n_missing_node_ways += 1
        if len(pts) < 2:
            continue
        if not any(inside(nodes[n][0], nodes[n][1]) for n in pts):
            continue
        kept_ways[wid] = tags
        mode, implied, reversible = oneway_mode(tags)
        memb = way_routes.get(wid, [])
        base = {k: tags[k] for k in EDGE_TAGS if k in tags}
        routes = sorted({lab for lab, _, _ in memb})
        for nid in pts:
            if nid not in G:
                lon, lat, ntags = nodes[nid]
                G.add_node(nid, x=lon, y=lat, osmid=nid, **ntags)
        dirs_fwd = edge_route_dirs(memb, mode, False)
        dirs_rev = edge_route_dirs(memb, mode, True)
        for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            if a == b:
                continue
            L = haversine_m(nodes[a][0], nodes[a][1], nodes[b][0], nodes[b][1])
            common = dict(base, osmid=wid, seq=i, length=L,
                          oneway=(mode != "both"), oneway_implied=implied,
                          reversible=reversible, routes="|".join(routes))
            if mode in ("fwd", "both"):
                G.add_edge(a, b, reversed=False, route_dir="|".join(dirs_fwd), **common)
            if mode in ("rev", "both"):
                G.add_edge(b, a, reversed=True, route_dir="|".join(dirs_rev), **common)
    return G, kept_ways, n_missing_node_ways


def graph_stats(G, rel_rows, kept_ways):
    by_hw = collections.defaultdict(lambda: dict(edges=0, km=0.0, km_with_lanes=0.0,
                                                 implied_oneway=0, km_with_route_dir=0.0))
    for _, _, d in G.edges(data=True):
        s = by_hw[d.get("highway", "?")]
        km = d["length"] / 1000
        s["edges"] += 1
        s["km"] += km
        if "lanes" in d:
            s["km_with_lanes"] += km
        if d["oneway_implied"]:
            s["implied_oneway"] += 1
        if any(p.split(":")[1][:1] in "NSEW" for p in d["route_dir"].split("|") if ":" in p):
            s["km_with_route_dir"] += km
    out = {}
    for hw, s in sorted(by_hw.items(), key=lambda kv: -kv[1]["km"]):
        out[hw] = dict(edges=s["edges"], km=round(s["km"], 1),
                       lanes_coverage=round(s["km_with_lanes"] / s["km"], 3) if s["km"] else 0,
                       route_dir_coverage=round(s["km_with_route_dir"] / s["km"], 3) if s["km"] else 0,
                       implied_oneway_edges=s["implied_oneway"])
    nets = collections.Counter(r["network"] for r in rel_rows)
    return dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(), ways=len(kept_ways),
                route_relations=dict(nets), by_highway=out)


# ───────────────────────── 저장 / 불러오기 ─────────────────────────
BOOL_EDGE = ("oneway", "oneway_implied", "reversible", "reversed")


def save_graphml(G, path):
    import networkx as nx
    H = G.copy()
    for _, d in H.nodes(data=True):
        for k, v in list(d.items()):
            d[k] = str(v)
    for _, _, d in H.edges(data=True):
        for k, v in list(d.items()):
            d[k] = str(v)
    nx.write_graphml(H, path)


def load_graph(path):
    """graphml → MultiDiGraph (타입 복원). osmnx.load_graphml로도 열림."""
    import networkx as nx
    G = nx.read_graphml(path, node_type=int, force_multigraph=True)
    for _, d in G.nodes(data=True):
        d["x"], d["y"], d["osmid"] = float(d["x"]), float(d["y"]), int(d["osmid"])
    for _, _, d in G.edges(data=True):
        d["length"] = float(d["length"])
        d["osmid"], d["seq"] = int(d["osmid"]), int(d["seq"])
        for k in BOOL_EDGE:
            d[k] = d[k] == "True"
    return G


def save_gpkg(G, path):
    import geopandas as gpd
    from shapely.geometry import LineString, Point
    nrows = [dict(osmid=n, **{k: v for k, v in d.items() if k not in ("x", "y", "osmid")},
                  geometry=Point(d["x"], d["y"])) for n, d in G.nodes(data=True)]
    erows = []
    for u, v, k, d in G.edges(keys=True, data=True):
        a, b = G.nodes[u], G.nodes[v]
        erows.append(dict(u=u, v=v, key=k, **d,
                          geometry=LineString([(a["x"], a["y"]), (b["x"], b["y"])])))
    fix = lambda df: df.rename(columns=lambda c: c.replace(":", "_"))
    path = Path(path)
    if path.exists():
        path.unlink()
    fix(gpd.GeoDataFrame(nrows, crs="EPSG:4326")).to_file(path, layer="nodes", driver="GPKG")
    fix(gpd.GeoDataFrame(erows, crs="EPSG:4326")).to_file(path, layer="edges", driver="GPKG")


# ───────────────────────── main ─────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--meta", required=True, help="PeMS d07_text_meta_*.txt 또는 LargeST ca_meta.csv")
    ap.add_argument("--out", default="osm_d7")
    ap.add_argument("--buffer-km", type=float, default=8.0)
    ap.add_argument("--classes", default=",".join(ROAD_CLASSES),
                    help="포함할 highway 값 (쉼표 구분)")
    ap.add_argument("--no-gpkg", action="store_true", help="gpkg 저장 생략 (빠름)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = pbf_tag(args.pbf)
    t0 = time.time()
    lap = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    bbox, sensor_info = load_bbox(args.meta, args.buffer_km)
    lap(f"bbox {bbox}  센서 {sensor_info}")

    way_routes, rel_rows = read_routes(args.pbf)
    lap(f"route relation {len(rel_rows):,}개, 노선 소속 way {len(way_routes):,}개")

    ways = read_ways(args.pbf, way_routes, args.classes.split(","))
    node_ids = {n for _, nids in ways.values() for n in nids}
    lap(f"대상 way {len(ways):,}개 (socal 전체), 노드 ID {len(node_ids):,}개")

    nodes = read_nodes(args.pbf, node_ids)
    lap(f"노드 좌표 {len(nodes):,}개")

    G, kept_ways, n_missing = build_graph(ways, nodes, way_routes, bbox)
    lap(f"그래프: 노드 {G.number_of_nodes():,}, 엣지 {G.number_of_edges():,}, way {len(kept_ways):,}"
        f" (노드 누락 way {n_missing})")

    stats = graph_stats(G, rel_rows, kept_ways)
    print(json.dumps(stats["by_highway"], indent=1, ensure_ascii=False))

    gml = out / f"d7_graph_{tag}.graphml"
    save_graphml(G, gml)
    lap(f"저장 {gml}")
    if not args.no_gpkg:
        gpkg = out / f"d7_graph_{tag}.gpkg"
        save_gpkg(G, gpkg)
        lap(f"저장 {gpkg}")

    import pandas as pd
    pd.DataFrame([dict(way_id=wid, highway=t.get("highway"), ref=t.get("ref", ""),
                       routes="|".join(sorted({l for l, _, _ in way_routes.get(wid, [])})),
                       route_roles="|".join(f"{l}:{r or '-'}:{d or '-'}" for l, r, d in way_routes.get(wid, [])),
                       tags_json=json.dumps(t, ensure_ascii=False))
                  for wid, t in kept_ways.items()]).to_csv(out / f"d7_ways_{tag}.csv", index=False)
    used = {l for wid in kept_ways for l, _, _ in way_routes.get(wid, [])}
    pd.DataFrame([r for r in rel_rows if r["label"] in used]) \
        .to_csv(out / f"d7_routes_{tag}.csv", index=False)

    meta = dict(pbf=str(args.pbf), pbf_timestamp=pbf_timestamp(args.pbf), tag=tag,
                bbox=bbox, buffer_km=args.buffer_km, classes=args.classes.split(","),
                implied_oneway=sorted(IMPLIED_ONEWAY), route_networks=ROUTE_NETWORKS,
                sensors=sensor_info, osmium=getattr(osmium, "__version__", ""),
                built_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                elapsed_s=round(time.time() - t0), stats=stats)
    (out / f"d7_meta_{tag}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    lap("완료")


if __name__ == "__main__":
    main()
