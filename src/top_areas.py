"""Top 10 provinces and communes by people living > 10 km from a mapped facility.

Boundaries: OCHA COD-AB Burkina Faso (HDX, 17 regions / 47 provinces /
351 communes), unzipped in data/boundaries/.
Each 1 km cell centre (lon/lat from the grid transform) goes to the polygon
that contains it; centres just outside every polygon (border cells) go to the
nearest polygon, and their number is printed.

Run: python src/top_areas.py
"""
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
LIMIT_KM = 10.0


def assign(lon, lat, level):
    feats = json.load(open(ROOT / "data" / "boundaries" / f"bfa_admin{level}.geojson",
                           encoding="utf-8"))["features"]
    polys = [shape(f["geometry"]) for f in feats]
    names = [f["properties"][f"adm{level}_name"] for f in feats]
    parents = [f["properties"].get(f"adm{level - 1}_name", "") for f in feats]
    pts = shapely.points(lon, lat)
    tree = shapely.STRtree(polys)
    pi, gi = tree.query(pts, predicate="intersects")
    idx = np.full(len(pts), -1)
    idx[pi] = gi                                   # a point on a shared edge keeps one
    out = np.flatnonzero(idx < 0)
    if out.size:
        _, near = tree.query_nearest(pts[out], return_distance=False, all_matches=False)
        idx[out] = near
    return idx, np.array(names), np.array(parents), out.size


def main():
    d = np.load(ROOT / "data" / "prepared" / "prepared_1km.npz")
    km = np.load(ROOT / "data" / "prepared" / "distances_1km.npy")
    t = d["grid_transform"]                        # EPSG:4326, 1/120 degree
    lon = t[2] + (d["cell_col"] + 0.5) * t[0]
    lat = t[5] + (d["cell_row"] + 0.5) * t[4]
    pop = d["cell_pop"].astype(np.float64)
    far = km > LIMIT_KM
    print(f"beyond {LIMIT_KM:.0f} km: {pop[far].sum():,.0f} of {pop.sum():,.0f} people "
          f"({100 * pop[far].sum() / pop.sum():.1f} %)")

    for level, label, parent in ((2, "Province", "Region"), (3, "Commune", "Province")):
        idx, names, parents, n_out = assign(lon, lat, level)
        print(f"\n{label}s: {n_out:,} border cells assigned to the nearest polygon")
        n = len(names)
        far_pop = np.bincount(idx[far], weights=pop[far], minlength=n)
        all_pop = np.bincount(idx, weights=pop, minlength=n)
        order = np.argsort(far_pop)[::-1][:10]
        rows = [f"Rank,{label},{parent},People beyond 10 km,Population,Share beyond 10 km (%)"]
        print(f"{'#':>2} {label:<22}{parent:<18}{'> 10 km':>12}{'population':>13}{'share':>8}")
        for r, i in enumerate(order, 1):
            share = 100 * far_pop[i] / all_pop[i]
            print(f"{r:>2} {names[i]:<22}{parents[i]:<18}{far_pop[i]:>12,.0f}{all_pop[i]:>13,.0f}{share:>7.1f}%")
            rows.append(f"{r},{names[i]},{parents[i]},{far_pop[i]:.0f},{all_pop[i]:.0f},{share:.1f}")
        top = far_pop[order].sum()
        print(f"   top 10 = {top:,.0f} people, {100 * top / pop[far].sum():.1f} % of everyone beyond 10 km")
        dest = ROOT / "report" / "final_results" / f"top10_{label.lower()}s_beyond_10km.csv"
        dest.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
