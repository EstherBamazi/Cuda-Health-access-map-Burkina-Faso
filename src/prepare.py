"""D1 Topic 07 - step 1 (CPU): prepare cells and facilities for the GPU kernels.

Reads a WorldPop grid, keeps cells with population > 0, takes each cell's
centre (no resampling, so the population total is unchanged) and projects
cells and facilities to a Transverse Mercator centred on 1.5 deg W (metres,
float32). Writes one .npz that the distance / histogram kernels read.

Usage (from the repo root):
    python src/prepare.py --grid 1km
    python src/prepare.py --grid 100m
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

ROOT = Path(__file__).resolve().parent.parent  # repo root
GRIDS = {
    "1km": ROOT / "data" / "worldpop" / "bfa_ppp_2020_1km_Aggregated.tif",
    "100m": ROOT / "data" / "worldpop" / "bfa_ppp_2020.tif",
}
FACILITIES = ROOT / "data" / "facilities" / "facilities_all_20261204.csv"
OUT_DIR = ROOT / "data" / "prepared"

LON_0 = -1.5
TM = f"+proj=tmerc +lat_0=0 +lon_0={LON_0} +k=1 +x_0=500000 +y_0=0 +datum=WGS84 +units=m +no_defs"
CHUNK = 5_000_000  # cells projected per call, keeps memory flat on the 100 m grid


def project(lon, lat):
    """lon/lat (float64 degrees) -> TM metres (float64), in chunks."""
    x = np.empty_like(lon)
    y = np.empty_like(lat)
    for s in range(0, lon.size, CHUNK):
        e = s + CHUNK
        xs, ys = warp_transform("EPSG:4326", TM, lon[s:e], lat[s:e])
        x[s:e], y[s:e] = xs, ys
    return x, y


def load_cells(path):
    with rasterio.open(path) as src:
        pop = src.read(1, masked=True)
        tr, shape, crs = src.transform, src.shape, src.crs
    valid = ~np.ma.getmaskarray(pop)
    total_valid = float(pop.filled(0)[valid].astype(np.float64).sum())
    keep = valid & (pop.filled(0) > 0)
    rows, cols = np.nonzero(keep)
    p = pop.data[rows, cols].astype(np.float32)
    # cell centres: affine transform applied to (col + 0.5, row + 0.5)
    lon = tr.c + (cols + 0.5) * tr.a + (rows + 0.5) * tr.b
    lat = tr.f + (cols + 0.5) * tr.d + (rows + 0.5) * tr.e
    return dict(rows=rows.astype(np.int32), cols=cols.astype(np.int32), pop=p,
                lon=lon, lat=lat, shape=shape, transform=tr, crs=str(crs),
                total_valid=total_valid)


def load_facilities(path):
    ids, lon, lat, in_bfa = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ids.append(r["osm_id"])
            lon.append(float(r["lon"]))
            lat.append(float(r["lat"]))
            in_bfa.append(int(r["in_bfa"]))
    return np.array(ids), np.array(lon), np.array(lat), np.array(in_bfa, dtype=np.int8)


def tm_scale_factor(lon, lat):
    """Point scale factor of the TM projection (series, accurate to ~1e-6 here)."""
    dl = np.radians(lon - LON_0)
    phi = np.radians(lat)
    return 1 + (dl * np.cos(phi)) ** 2 / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", choices=GRIDS, default="1km")
    args = ap.parse_args()
    t0 = time.perf_counter()

    c = load_cells(GRIDS[args.grid])
    cx, cy = project(c["lon"], c["lat"])
    fid, flon, flat, fin = load_facilities(FACILITIES)
    fx, fy = project(flon, flat)

    cx32, cy32 = cx.astype(np.float32), cy.astype(np.float32)
    fx32, fy32 = fx.astype(np.float32), fy.astype(np.float32)

    # ---- checks -------------------------------------------------------------
    kept_total = float(c["pop"].astype(np.float64).sum())
    assert abs(kept_total - c["total_valid"]) < 1e-6 * c["total_valid"], "population total changed"
    allc = np.concatenate([cx, fx]), np.concatenate([cy, fy])
    assert np.abs(allc[0]).max() < 2e6 and np.abs(allc[1]).max() < 2e6, "coords >= 2e6 m: float32 precision"
    f32_err = max(np.abs(cx32 - cx).max(), np.abs(cy32 - cy).max(), np.abs(fx32 - fx).max(), np.abs(fy32 - fy).max())
    k = tm_scale_factor(np.concatenate([c["lon"], flon]), np.concatenate([c["lat"], flat]))

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"prepared_{args.grid}.npz"
    np.savez(out,
             cell_x=cx32, cell_y=cy32, cell_pop=c["pop"], cell_row=c["rows"], cell_col=c["cols"],
             fac_x=fx32, fac_y=fy32, fac_id=fid, fac_in_bfa=fin,
             grid_shape=np.array(c["shape"], dtype=np.int32),
             grid_transform=np.array(tuple(c["transform"])[:6], dtype=np.float64),
             grid_crs=np.array(c["crs"]), proj=np.array(TM))

    print(f"grid            : {args.grid}  {GRIDS[args.grid].name}  {c['shape'][1]} x {c['shape'][0]}")
    print(f"populated cells : {c['pop'].size:,}")
    print(f"population      : {kept_total:,.0f}  (raster total {c['total_valid']:,.0f}, unchanged)")
    print(f"facilities      : {fx.size}  ({int(fin.sum())} in BFA + {int((fin == 0).sum())} cross-border)")
    print(f"x range (m)     : {allc[0].min():,.0f} .. {allc[0].max():,.0f}")
    print(f"y range (m)     : {allc[1].min():,.0f} .. {allc[1].max():,.0f}")
    print(f"float32 rounding: max {f32_err:.3f} m")
    print(f"TM scale factor : max {k.max():.5f}  (distance stretch up to {100 * (k.max() - 1):.2f} %)")
    print(f"distance pairs  : {c['pop'].size * fx.size:.2e}")
    print(f"written         : {out}  ({out.stat().st_size / 1e6:.1f} MB)  in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
