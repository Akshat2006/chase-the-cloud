"""Dump the structure of one raw Meteosat file (.nat via satpy, or NetCDF/HDF5 via h5py) so that
dataset names, units, calibration and geolocation are verified before anything is hard-coded.

  python scripts/inspect_sample.py data/raw/meteosat_iodc/<file>.nat  >> docs/data.md
"""
from __future__ import annotations

import sys
from pathlib import Path


def inspect_native(path: Path) -> None:
    from satpy import Scene

    scn = Scene(reader="seviri_l1b_native", filenames=[str(path)])
    print(f"### {path.name}  ({path.stat().st_size / 1e6:.1f} MB)\n")
    print("available datasets:", ", ".join(sorted(scn.available_dataset_names())), "\n")
    for name in ["IR_108", "WV_062", "WV_073", "IR_120"]:
        scn.load([name], calibration="brightness_temperature")
        da = scn[name]
        area = da.attrs["area"]
        print(f"- **{name}** shape={da.shape} dtype={da.dtype} units={da.attrs.get('units')} "
              f"wavelength={da.attrs.get('wavelength')} range=[{float(da.min()):.1f}, {float(da.max()):.1f}]")
    a = scn["IR_108"].attrs
    print(f"\nplatform={a.get('platform_name')} start={a.get('start_time')} end={a.get('end_time')}")
    print(f"area: {area.area_id}  proj: {area.crs.to_proj4()}")
    print(f"orbital_parameters: {a.get('orbital_parameters')}")


def inspect_h5(path: Path) -> None:
    import h5py

    print(f"### {path.name}  ({path.stat().st_size / 1e6:.1f} MB)\n```")
    with h5py.File(path, "r") as f:
        for k, v in f.attrs.items():
            print(f"@{k} = {v!r}"[:200])

        def show(name, obj):
            if isinstance(obj, h5py.Dataset):
                attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in obj.attrs.items()}
                print(f"{name}: shape={obj.shape} dtype={obj.dtype} attrs={attrs}"[:400])
        f.visititems(show)
    print("```")


def main():
    for p in map(Path, sys.argv[1:]):
        (inspect_native if p.suffix == ".nat" else inspect_h5)(p)


if __name__ == "__main__":
    main()
