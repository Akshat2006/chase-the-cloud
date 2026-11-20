"""Meteosat SEVIRI IODC: target grid, readers and area-average regridding.

Pipeline per scan:  raw file (.nat full disk, or Data-Tailor NetCDF crop)
    -> calibrated brightness temperature (K) + lon/lat per native pixel
    -> bucket (area) average onto the regular 0.1 deg grid in configs/data/meteosat_iodc.yaml
    -> one interim .npz per 15-min slot (data/interim/meteosat_iodc/YYYY/MM/DD/YYYYmmddTHHMM.npz)
scripts/preprocess.py then stacks interim frames into monthly zarr on a regular timeline.

Reader-specific names (satpy channel names, Tailor NetCDF variable names) are listed in the config
and documented in docs/data.md after scripts/inspect_sample.py has been run on a real file.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAT_LON_IODC = 45.5          # Meteosat-9 IODC sub-satellite longitude (deg E)
R_EARTH_KM = 6378.169        # SEVIRI reference ellipsoid (equatorial)
H_GEO_KM = 35785.831         # satellite height above the equator


# ----------------------------------------------------------------------------- grid
@dataclass(frozen=True)
class Grid:
    lon0: float
    lon1: float
    lat0: float
    lat1: float
    res: float

    @property
    def nx(self) -> int:
        return int(round((self.lon1 - self.lon0) / self.res))

    @property
    def ny(self) -> int:
        return int(round((self.lat1 - self.lat0) / self.res))

    @property
    def lons(self) -> np.ndarray:            # cell centres, west -> east
        return self.lon0 + (np.arange(self.nx) + 0.5) * self.res

    @property
    def lats(self) -> np.ndarray:            # cell centres, north -> south (row 0 = north)
        return self.lat1 - (np.arange(self.ny) + 0.5) * self.res

    def index(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row/col of each point and an inside-grid mask."""
        fin = np.isfinite(lon) & np.isfinite(lat)
        col = np.floor((np.where(fin, lon, -1e6) - self.lon0) / self.res).astype(np.int64)
        row = np.floor((self.lat1 - np.where(fin, lat, 1e6)) / self.res).astype(np.int64)
        ok = fin & (col >= 0) & (col < self.nx) & (row >= 0) & (row < self.ny)
        return row, col, ok

    def tile_slices(self, lon: tuple[float, float], lat: tuple[float, float]) -> tuple[slice, slice]:
        c0 = int(round((lon[0] - self.lon0) / self.res))
        c1 = int(round((lon[1] - self.lon0) / self.res))
        r0 = int(round((self.lat1 - lat[1]) / self.res))
        r1 = int(round((self.lat1 - lat[0]) / self.res))
        return slice(r0, r1), slice(c0, c1)


def grid_from_cfg(cfg: dict) -> Grid:
    g = cfg["grid"]
    return Grid(g["lon"][0], g["lon"][1], g["lat"][0], g["lat"][1], g["res_deg"])


def bucket_average(values: np.ndarray, lon: np.ndarray, lat: np.ndarray, grid: Grid,
                   min_count: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Area-average scattered native pixels into grid cells. Returns (mean, count)."""
    v, lo, la = values.ravel(), lon.ravel(), lat.ravel()
    row, col, ok = grid.index(lo, la)
    ok &= np.isfinite(v)
    flat = row[ok] * grid.nx + col[ok]
    n = grid.ny * grid.nx
    s = np.bincount(flat, weights=v[ok].astype(np.float64), minlength=n)
    c = np.bincount(flat, minlength=n)
    mean = np.where(c >= min_count, s / np.maximum(c, 1), np.nan)
    return mean.reshape(grid.ny, grid.nx).astype(np.float32), c.reshape(grid.ny, grid.nx)


# ----------------------------------------------------------------------------- geometry
def view_zenith_deg(lat: np.ndarray, lon: np.ndarray, sat_lon: float = SAT_LON_IODC) -> np.ndarray:
    """Satellite viewing zenith angle (spherical Earth) for a geostationary satellite."""
    la, dl = np.radians(lat), np.radians(np.asarray(lon) - sat_lon)
    cos_g = np.cos(la) * np.cos(dl)                       # central angle to sub-satellite point
    g = np.arccos(np.clip(cos_g, -1, 1))
    r, R = R_EARTH_KM + H_GEO_KM, R_EARTH_KM
    d = np.sqrt(R * R + r * r - 2 * R * r * cos_g)        # slant range
    sin_vza = r * np.sin(g) / d
    return np.degrees(np.arcsin(np.clip(sin_vza, -1, 1)))


def parallax_shift_km(cloud_top_km: float, vza_deg: np.ndarray) -> np.ndarray:
    """Horizontal displacement of a cloud top of given height (flat-Earth approximation)."""
    return cloud_top_km * np.tan(np.radians(vza_deg))


# ----------------------------------------------------------------------------- readers
SATPY_CHANNELS = {"IR_108": "IR_108", "WV_062": "WV_062", "WV_073": "WV_073", "IR_120": "IR_120"}


def slot_of(t: dt.datetime, minutes: int = 15) -> dt.datetime:
    """Nominal repeat-cycle slot (scan start floored to the cycle)."""
    return t.replace(minute=(t.minute // minutes) * minutes, second=0, microsecond=0)


def read_native(path: str | Path, channels: list[str], grid: Grid, margin_deg: float = 1.5) -> dict:
    """Full-disk SEVIRI native (.nat) -> calibrated Tb on the grid (satpy reader seviri_l1b_native)."""
    from satpy import Scene

    scn = Scene(reader="seviri_l1b_native", filenames=[str(path)])
    names = [SATPY_CHANNELS[c] for c in channels]
    scn.load(names, calibration="brightness_temperature")
    scn = scn.crop(ll_bbox=(grid.lon0 - margin_deg, grid.lat0 - margin_deg,
                            grid.lon1 + margin_deg, grid.lat1 + margin_deg))
    out, counts = {}, None
    for c, n in zip(channels, names):
        da = scn[n]
        lon, lat = da.attrs["area"].get_lonlats()
        out[c], counts = bucket_average(np.asarray(da.values, np.float64), lon, lat, grid)
    first = scn[names[0]]
    start = first.attrs.get("start_time")
    meta = {
        "start_time": start, "end_time": first.attrs.get("end_time"),
        "platform": first.attrs.get("platform_name", ""), "sensor": first.attrs.get("sensor", ""),
        "min_count": int(counts.min()), "source": Path(path).name,
    }
    return {"channels": out, "meta": meta}


SEVIRI_IR_STEP_M = 3000.403165817260742      # IR sampling distance at nadir; pixel centres sit at k * step
SEVIRI_GEOS = "+proj=geos +lon_0={lon0} +h=35785831 +sweep=y +a=6378169.0 +b=6356583.8 +units=m +no_defs"
MSG_PLATFORM_IDS = {"MSG1": 321, "MSG2": 322, "MSG3": 323, "MSG4": 324}
MSG_PLATFORM_NAMES = {"MSG1": "Meteosat-8", "MSG2": "Meteosat-9", "MSG3": "Meteosat-10", "MSG4": "Meteosat-11"}


def effective_radiance_to_bt(rad: np.ndarray, channel: str, platform_id: int, scan_time: dt.datetime) -> np.ndarray:
    """SEVIRI effective radiance (mW m-2 sr-1 (cm-1)-1) -> brightness temperature (K), using satpy's
    official per-platform coefficients (the same conversion the native reader applies)."""
    import xarray as xr
    from satpy.readers.core.seviri import IRCalibrationType, SEVIRICalibrationAlgorithm

    algo = SEVIRICalibrationAlgorithm(platform_id=platform_id, scan_time=scan_time)
    return np.asarray(algo.ir_calibrate(xr.DataArray(rad), channel, IRCalibrationType.effective_radiance).values)


def read_tailored_netcdf(path: str | Path, channels: list[str], grid: Grid, var_map: dict, lattice: dict,
                         sat_lon: float = SAT_LON_IODC) -> dict:
    """Data-Tailor NetCDF crop (HRSEVIRI, netcdf4) -> Tb on the grid.

    Verified on 2026-11-20 against the native route for the same scan (IR_108 MAE 0.02 K):
    - values are effective radiances; fill value -1000 -> NaN; converted with satpy's coefficients.
    - the file's x/y coordinates are slightly off-scale (2999.2 / 2999.7 m instead of 3000.4 m), so pixels
      are placed on the true SEVIRI lattice instead: column i -> (kx0 + i) * step, row j -> (ky0 + j) * step,
      with y ascending (row 0 = south). kx0/ky0 come from the config and were fitted for the configured ROI;
      a different ROI must be re-verified, so a mismatch raises.
    """
    import pyproj
    import xarray as xr

    with xr.open_dataset(path, mask_and_scale=False) as ds:
        x, y = ds["x"].values, ds["y"].values
        kx0, ky0 = int(lattice["kx0"]), int(lattice["ky0"])
        if (x.size, y.size) != (lattice["nx"], lattice["ny"]) or not (y[1] > y[0] and x[1] > x[0]) \
                or abs(x[0] / SEVIRI_IR_STEP_M - kx0) > 1 or abs(y[0] / SEVIRI_IR_STEP_M - ky0) > 1.5:
            raise ValueError(f"{Path(path).name}: Tailor grid ({x.size}x{y.size}, x0/step={x[0] / SEVIRI_IR_STEP_M:.2f},"
                             f" y0/step={y[0] / SEVIRI_IR_STEP_M:.2f}) differs from the verified lattice {lattice}; "
                             "re-verify against the native route before using this ROI")
        product = str(ds.attrs.get("EPCT_product_name", ""))
        sat = product.split("-")[0]
        if sat not in MSG_PLATFORM_IDS:
            raise ValueError(f"{Path(path).name}: cannot tell the MSG platform from product name {product!r}")
        start = dt.datetime.strptime(ds.attrs["EPCT_start_sensing_time"], "%Y%m%dT%H%M%SZ")
        stop = dt.datetime.strptime(ds.attrs["EPCT_stop_sensing_time"], "%Y%m%dT%H%M%SZ")
        rads = {c: ds[var_map[c]].values.astype(np.float64) for c in channels}

    xs = (kx0 + np.arange(x.size)) * SEVIRI_IR_STEP_M
    ys = (ky0 + np.arange(y.size)) * SEVIRI_IR_STEP_M
    tr = pyproj.Transformer.from_crs(pyproj.CRS(SEVIRI_GEOS.format(lon0=sat_lon)), "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(*np.meshgrid(xs, ys))
    lon, lat = np.where(np.isfinite(lon), lon, np.nan), np.where(np.isfinite(lat), lat, np.nan)
    out, counts = {}, None
    for c in channels:
        rad = rads[c]
        rad[rad <= 0] = np.nan
        bt = effective_radiance_to_bt(rad, c, MSG_PLATFORM_IDS[sat], start)
        out[c], counts = bucket_average(bt, lon, lat, grid)
    meta = {"start_time": start, "end_time": stop, "platform": MSG_PLATFORM_NAMES[sat], "sensor": "seviri",
            "min_count": int(counts.min()), "source": Path(path).name}
    return {"channels": out, "meta": meta}


# ----------------------------------------------------------------------------- interim frames
def interim_path(root: Path, slot: dt.datetime) -> Path:
    return Path(root) / f"{slot:%Y/%m/%d}" / f"{slot:%Y%m%dT%H%M}.npz"


def save_interim(root: Path, slot: dt.datetime, frame: dict) -> Path:
    p = interim_path(root, slot)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in frame["meta"].items()}
    np.savez_compressed(p, **{f"ch_{k}": v for k, v in frame["channels"].items()},
                        meta=np.array(repr(meta)))
    return p


def load_interim(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    import ast

    z = np.load(path)
    ch = {k[3:]: z[k] for k in z.files if k.startswith("ch_")}
    return ch, ast.literal_eval(str(z["meta"]))
