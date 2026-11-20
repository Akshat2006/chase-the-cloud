"""Static fields. Milestone 1: Natural Earth coastline (for GIF / geolocation checks).
Milestone 1b: elevation (ETOPO 2022, 60 arc-sec surface) and land fraction on the 0.1 deg grid.
Land fraction is derived from ETOPO: the share of each cell's 60 arc-sec points with z > 0.

  python scripts/download_static.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctc.data import meteosat as ms  # noqa: E402
from ctc.utils.repro import REPO_ROOT, load_yaml  # noqa: E402

NE_COAST = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
            "ne_50m_coastline.geojson")
ETOPO_NCSS = ("https://www.ngdc.noaa.gov/thredds/ncss/grid/global/ETOPO2022/60s/60s_surface_elev_netcdf/"
              "ETOPO_2022_v1_60s_N90W180_surface.nc")


def etopo(raw: Path, out: Path, grid: ms.Grid, margin_deg: float = 2.0) -> None:
    """Fetch a cropped ETOPO 2022 grid, then area-average elevation and land fraction onto the grid."""
    import xarray as xr

    if out.exists():
        print(f"exists: {out}")
        return
    if not raw.exists():
        params = {"var": "z", "north": grid.lat1 + margin_deg, "south": grid.lat0 - margin_deg,
                  "west": grid.lon0 - margin_deg, "east": grid.lon1 + margin_deg, "disableProjSubset": "on",
                  "horizStride": 1, "addLatLon": "false", "accept": "netcdf"}
        raw.parent.mkdir(parents=True, exist_ok=True)
        tmp = raw.with_suffix(".part")
        with requests.get(ETOPO_NCSS, params=params, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    f.write(chunk)
        tmp.replace(raw)
    with xr.open_dataset(raw) as ds:
        lon, lat = np.meshgrid(ds["lon"].values, ds["lat"].values)
        z = ds["z"].values.astype(np.float64)
    elevation, count = ms.bucket_average(z, lon, lat, grid)
    land_fraction, _ = ms.bucket_average((z > 0).astype(np.float64), lon, lat, grid)
    if count.min() < 1:
        raise RuntimeError("ETOPO crop leaves some grid cells empty")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, elevation_m=elevation, land_fraction=land_fraction, lons=grid.lons, lats=grid.lats)
    print(f"wrote {out} {elevation.shape}; points per cell: {count.min()}-{count.max()}")


def coastline(out: Path, bbox) -> None:
    if out.exists():
        print(f"exists: {out}")
        return
    r = requests.get(NE_COAST, timeout=120)
    r.raise_for_status()
    gj = r.json()
    lon0, lon1, lat0, lat1 = bbox
    keep = []
    for f in gj["features"]:
        g = f["geometry"]
        parts = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        for p in parts:
            if any(lon0 - 2 <= x <= lon1 + 2 and lat0 - 2 <= y <= lat1 + 2 for x, y in p):
                keep.append(p)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "MultiLineString", "coordinates": keep}}]}),
        encoding="utf-8")
    print(f"wrote {out} ({len(keep)} line parts)")


def main():
    cfg = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
    g = cfg["grid"]
    coastline(REPO_ROOT / "data/static/ne_50m_coastline.geojson", (*g["lon"], *g["lat"]))
    etopo(REPO_ROOT / "data/raw/static/etopo_2022_60s_crop.nc", REPO_ROOT / "data/static/static_0p1deg.npz",
          ms.grid_from_cfg(cfg))


if __name__ == "__main__":
    main()
