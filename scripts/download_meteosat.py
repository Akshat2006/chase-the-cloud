"""Meteosat SEVIRI IODC downloader (EUMETSAT Data Store).

  # search only (no credentials needed): counts, sizes, missing slots
  python scripts/download_meteosat.py --start 2025-07-01 --end 2025-07-07 --dry-run

  # download + convert to interim grid frames (needs EUMETSAT_KEY / EUMETSAT_SECRET)
  python scripts/download_meteosat.py --start 2025-07-01 --end 2025-07-07 --mode native

Behaviour
- Credentials only from env vars EUMETSAT_KEY / EUMETSAT_SECRET; never written to disk.
- Stops at the first licence/permission error (403); an expired or revoked token (401) is replaced once.
- Retries with exponential back-off only on HTTP 429 / 5xx / connection errors.
- Idempotent: slots whose interim frame already exists are skipped.
- native mode: streams each 271 MB .nat into data/raw, converts to the grid, deletes the .nat.
- tailor mode: Data Tailor customisation (server-side ROI + band filter), converts, deletes
  the customisation so the workspace quota is freed. Runs `tailor_workers` customisations in parallel.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctc.data import meteosat as ms  # noqa: E402
from ctc.utils.repro import REPO_ROOT, load_yaml  # noqa: E402

OS_URL = "https://api.eumetsat.int/data/search-products/1.0.0/os"


class AuthError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- search
def search(collection: str, start: dt.datetime, end: dt.datetime, page: int = 100) -> list[dict]:
    """Public OpenSearch (no credentials). Returns [{id, start, end, size_kb, platform}]."""
    out, si = [], 0
    while True:
        params = {"format": "json", "pi": collection, "dtstart": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "dtend": end.strftime("%Y-%m-%dT%H:%M:%SZ"), "c": page, "si": si, "sort": "start,time,1"}
        r = _get_with_retry(OS_URL, params)
        d = r.json()
        feats = d.get("features", [])
        for f in feats:
            p = f["properties"]
            t0, t1 = p["date"].split("/")
            out.append({
                "id": p["identifier"],
                "start": dt.datetime.fromisoformat(t0.replace("Z", "+00:00")).replace(tzinfo=None),
                "end": dt.datetime.fromisoformat(t1.replace("Z", "+00:00")).replace(tzinfo=None),
                "size_kb": p.get("productInformation", {}).get("size", 0),
                "platform": p["acquisitionInformation"][0]["platform"]["platformShortName"],
            })
        si += len(feats)
        if not feats or si >= int(d.get("totalResults", 0)):
            break
    return out


def _get_with_retry(url, params=None, retries=5, **kw):
    for k in range(retries + 1):
        try:
            r = requests.get(url, params=params, timeout=120, **kw)
        except (requests.ConnectionError, requests.Timeout) as e:    # ReadTimeout is not a ConnectionError
            if k == retries:
                raise
            print(f"  {type(e).__name__} from {url.split('/')[2]}; retrying", flush=True)
            time.sleep(min(300, 10 * 2 ** k))
            continue
        if r.status_code in (401, 403):
            raise AuthError(f"HTTP {r.status_code} from {url}")
        # the EUMETSAT gateway briefly answers 404/5xx during incidents (seen 2026-12-01): retry those too
        if r.status_code in (404, 429) or r.status_code >= 500:
            if k == retries:
                r.raise_for_status()
            time.sleep(min(300, 5 * 2 ** k))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError("unreachable")


def report(products: list[dict], start: dt.datetime, end: dt.datetime, dt_min: int) -> dict:
    slots = {ms.slot_of(p["start"], dt_min) for p in products}
    n_exp = int((end - start).total_seconds() // (dt_min * 60))
    expected = [start + dt.timedelta(minutes=dt_min * i) for i in range(n_exp)]
    missing = [s for s in expected if s not in slots]
    per_day = Counter(p["start"].date().isoformat() for p in products)
    dup = len(products) - len(slots)
    return {
        "n_products": len(products), "n_expected_slots": n_exp, "n_missing_slots": len(missing),
        "n_duplicate_slots": dup, "total_size_gb": round(sum(p["size_kb"] for p in products) / 1024 ** 2, 2),
        "mean_size_mb": round(sum(p["size_kb"] for p in products) / max(len(products), 1) / 1024, 1),
        "platforms": dict(Counter(p["platform"] for p in products)),
        "per_day": dict(sorted(per_day.items())),
        "missing_slots": [s.strftime("%Y-%m-%d %H:%M") for s in missing[:200]],
    }


# ----------------------------------------------------------------------------- download
_READ_LOCK = threading.Lock()          # netCDF4/HDF5 and satpy reads are not thread-safe: one at a time


def _classify(msg: str) -> str:
    """'licence' = permission refused (stop the run), 'token' = expired/revoked token (refresh once)."""
    low = msg.lower()
    if "required to access" in low or "403" in msg or "forbidden" in low:
        return "licence"
    if "401" in msg or "unauthorized" in low or "authentication error" in low:
        return "token"
    return "other"


def _redact(text: str) -> str:
    return re.sub(r"access_token=[^\s&]+", "access_token=<redacted>", text)


class TokenHolder:
    """Shared EUMETSAT token. Credentials only from env vars; a revoked/expired token is replaced once."""

    def __init__(self):
        import eumdac

        self.eumdac = eumdac
        # strip: a key pasted into Kaggle Secrets with a stray space/newline is rejected with 401
        key, secret = (os.environ.get(n, "").strip() for n in ("EUMETSAT_KEY", "EUMETSAT_SECRET"))
        if not key or not secret:
            raise AuthError("EUMETSAT_KEY / EUMETSAT_SECRET are not set in the environment")
        self._creds = (key, secret)
        self._lock = threading.Lock()
        self.generation = 0
        self._new()

    def _new(self, tries: int = 6):
        # The token endpoint sometimes answers 401/5xx for a few minutes during EUMETSAT incidents
        # (seen 2026-12-01 with valid keys), so retry for ~15 min before calling the keys bad.
        for k in range(tries):
            try:
                token = self.eumdac.AccessToken(self._creds)
                _ = token.access_token          # forces the token request
                break
            except Exception as e:              # noqa: BLE001
                if k == tries - 1:
                    raise AuthError(f"token request failed {tries} times: {e}") from None
                wait = 30 * 2 ** k if k < 4 else 300
                print(f"  token request failed ({str(e)[:120]}); retrying in {wait} s", flush=True)
                time.sleep(wait)
        self.token = token
        self.generation += 1

    def get(self):
        with self._lock:
            return self.token, self.generation

    def refresh(self, seen_generation: int):
        with self._lock:
            if self.generation == seen_generation:      # another worker may have refreshed already
                self._new()


def _fetch_native(cfg, p, grid, raw_dir: Path, eumdac, token):
    store = eumdac.DataStore(token)
    prod = store.get_product(collection_id=cfg["collection_id"], product_id=p["id"])
    nat_name = next(e for e in prod.entries if e.endswith(".nat"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    dst = raw_dir / nat_name
    try:
        with prod.open(entry=nat_name) as fsrc, open(dst, "wb") as fdst:
            shutil.copyfileobj(fsrc, fdst, length=4 * 1024 * 1024)
        with _READ_LOCK:
            return ms.read_native(dst, cfg["channels"], grid)
    finally:
        dst.unlink(missing_ok=True)


def _fetch_tailor(cfg, p, grid, raw_dir: Path, eumdac, token):
    from eumdac.tailor_models import Chain

    store, tailor = eumdac.DataStore(token), eumdac.DataTailor(token)
    tn = cfg["download"]["tailored_netcdf"]
    prod = store.get_product(collection_id=cfg["collection_id"], product_id=p["id"])
    cust = tailor.new_customisation(prod, Chain(**cfg["download"]["tailor_chain"]))
    try:
        t0 = time.time()
        while cust.status not in ("DONE", "FAILED", "KILLED", "INACTIVE"):
            if time.time() - t0 > 1800:
                raise RuntimeError(f"customisation still {cust.status} after 30 min")
            time.sleep(5)
        if cust.status != "DONE":
            raise RuntimeError(f"customisation {cust.status}: {_redact(cust.logfile[-600:])}")
        out_name = next(o for o in cust.outputs if o.endswith((".nc", ".nc4")))
        raw_dir.mkdir(parents=True, exist_ok=True)
        dst = raw_dir / f"{p['id']}.nc"
        try:
            with cust.stream_output(out_name) as fsrc, open(dst, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst)
            with _READ_LOCK:
                return ms.read_tailored_netcdf(dst, cfg["channels"], grid, tn["var_map"], tn["lattice"],
                                               cfg["sat_lon"])
        finally:
            dst.unlink(missing_ok=True)
    finally:
        try:
            cust.delete()                    # frees the Data Tailor workspace quota
        except Exception:                    # noqa: BLE001
            pass


def _one(fetch, cfg, p, grid, raw_dir, interim_dir, holder, max_retries: int, stop: threading.Event,
         deadline: float = float("inf")):
    slot = ms.slot_of(p["start"], cfg["dt_min"])
    refreshed = False
    for k in range(max_retries + 1):
        if stop.is_set() or time.time() > deadline:
            return "cancelled"
        token, gen = holder.get()
        try:
            frame = fetch(cfg, p, grid, raw_dir, holder.eumdac, token)
            ms.save_interim(interim_dir, slot, frame)
            return "done"
        except AuthError:
            raise
        except Exception as e:               # noqa: BLE001
            msg = _redact(str(e))
            kind = _classify(msg)
            # A 403 on a single product happens during EUMETSAT incidents (2026-12-03: "not found ...
            # Unauthorised (403)" mid-run), so it is retried like any error; a real licence problem fails
            # every scan, and download() stops after many consecutive failures.
            if kind == "token":
                if refreshed:                    # counted as a failed scan; a systemic problem trips the streak
                    print(f"  FAILED {p['id']}: still unauthorised after a fresh token: {msg[:150]}", flush=True)
                    return "failed"
                holder.refresh(gen)
                refreshed = True
                continue
            if k == max_retries:
                print(f"  FAILED {p['id']}: {msg[:200]}", flush=True)
                return "failed"
            time.sleep(min(300, 5 * 2 ** k))
    return "failed"


def download(mode: str, cfg, products, grid, raw_dir: Path, interim_dir: Path, max_retries: int,
             workers: int, max_scans: int | None = None, deadline: float = float("inf")) -> dict:
    holder = TokenHolder()
    fetch = _fetch_native if mode == "native" else _fetch_tailor
    todo = [p for p in products if not ms.interim_path(interim_dir, ms.slot_of(p["start"], cfg["dt_min"])).exists()]
    res = {"done": 0, "skipped": len(products) - len(todo), "failed": 0, "cancelled": 0}
    if max_scans is not None:
        todo = todo[:max_scans]
    print(f"{mode}: {len(todo)} scans to fetch with {workers} worker(s); {res['skipped']} already converted",
          flush=True)
    stop, t0 = threading.Event(), time.time()
    ex = ThreadPoolExecutor(max_workers=workers)
    futs = [ex.submit(_one, fetch, cfg, p, grid, raw_dir, interim_dir, holder, max_retries, stop, deadline)
            for p in todo]
    streak = 0                                   # consecutive failed scans
    try:
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            res[r] += 1
            streak = streak + 1 if r == "failed" else 0 if r == "done" else streak
            if streak >= 3 * workers + 10:
                stop.set()
                print(f"  {streak} scans in a row failed: stopping (licence or service problem); "
                      f"frames so far are kept", flush=True)
                break
            if time.time() > deadline and res["cancelled"] == 1:
                print(f"  time budget reached after {res['done']} scans: stopping so the frames so far get saved",
                      flush=True)
            if (i % 10 == 0 or i == len(futs)) and time.time() <= deadline:
                rate = (time.time() - t0) / i
                print(f"  {i}/{len(futs)} done={res['done']} failed={res['failed']} "
                      f"{rate:.0f} s/scan, about {rate * (len(futs) - i) / 3600:.1f} h left", flush=True)
    except AuthError:
        stop.set()
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/data/meteosat_iodc.yaml"))
    ap.add_argument("--start", required=True, help="YYYY-MM-DD (inclusive, UTC)")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD (inclusive, UTC)")
    ap.add_argument("--mode", choices=["tailor", "native"], default=None)
    ap.add_argument("--dry-run", action="store_true", help="search only; report counts/sizes/gaps")
    ap.add_argument("--report", default=None, help="write the dry-run report JSON here")
    ap.add_argument("--workers", type=int, default=None, help="parallel downloads (default: <mode>_workers from the config)")
    ap.add_argument("--max-scans", type=int, default=None, help="fetch at most this many scans (trial runs)")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop starting new scans after this long (default download.max_hours; Kaggle kills at 12 h)")
    args = ap.parse_args()
    t_start = time.time()

    cfg = load_yaml(args.config)
    grid = ms.grid_from_cfg(cfg)
    start = dt.datetime.fromisoformat(args.start)
    end = dt.datetime.fromisoformat(args.end) + dt.timedelta(days=1)

    products = []
    day = start
    while day < end:                       # search in 2-day windows (keeps pages small)
        nxt = min(day + dt.timedelta(days=2), end)
        products += search(cfg["collection_id"], day, nxt, cfg["download"]["search_page_size"])
        day = nxt
    # one product per slot (keep the first if duplicated)
    seen, uniq = set(), []
    for p in sorted(products, key=lambda p: p["start"]):
        s = ms.slot_of(p["start"], cfg["dt_min"])
        if s not in seen:
            seen.add(s)
            uniq.append(p)
    rep = report(products, start, end, cfg["dt_min"])
    interim = REPO_ROOT / cfg["paths"]["interim"]
    rep["already_converted"] = sum(ms.interim_path(interim, ms.slot_of(p["start"], cfg["dt_min"])).exists()
                                   for p in uniq)
    summary = {k: v for k, v in rep.items() if k not in ("per_day", "missing_slots")}
    print(json.dumps(summary, indent=2))
    if rep["missing_slots"]:
        print(f"first missing slots: {rep['missing_slots'][:10]}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if args.dry_run:
        return

    mode = args.mode or cfg["download"]["mode"]
    raw = REPO_ROOT / cfg["paths"]["raw"]
    workers = args.workers or cfg["download"].get(f"{mode}_workers", 3 if mode == "tailor" else 1)
    try:
        max_h = args.max_hours or cfg["download"].get("max_hours") or float("inf")
        res = download(mode, cfg, uniq, grid, raw, interim, cfg["download"]["max_retries"], workers, args.max_scans,
                       deadline=t_start + max_h * 3600)
    except AuthError as e:
        print(f"AUTH ERROR - stopping without retry: {e}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
