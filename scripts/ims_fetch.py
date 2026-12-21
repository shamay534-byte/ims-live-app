#!/usr/bin/env python3
"""Download the latest IMS ICON-IL / COSMO-IL run and pack it like the ECMWF grids.

The IMS data portal (data.israel-meteo-service.org) serves the raw model output over
NTLM-authenticated HTTPS:

  IMS_ICON/IE_<run>_<var>.nc.bz2    NetCDF, 0.025deg 201x281 (lon 32-37, lat 29-36), hourly
  IMS_COSMO/C3_<run>_<VAR>.grb      GRIB2,  0.025deg  81x201 (lon 34-36, lat 29-34), hourly

Credentials come from the environment (never written to disk or committed):
  IMS_USER, IMS_PASS

Output mirrors scripts/ecmwf_fetch.py so the web app renders every model the same way:
  <out>/<dir>/manifest.json
  <out>/<dir>/<runId>/<field>.bin   int16 LE, steps x nlat x nlon, value = q*scale+offset

Field ids are identical to the ECMWF ones (t2m, rh2m, u10, v10, gust, tp, tcc, msl, cape,
and t_<lev>/u_<lev>/v_<lev>/r_<lev>/gh_<lev>), so lib/catalog.ts needs no per-model fields.

Usage:
  IMS_USER=... IMS_PASS=... python3 scripts/ims_fetch.py --model both \
      [--out public/data] [--max-step 90] [--stride 1] [--run 2026121400]
"""
from __future__ import annotations

import argparse
import bz2
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

try:
    import eccodes
except ImportError:  # pragma: no cover
    sys.exit("ecCodes is required: pip install eccodes")
try:
    import netCDF4
except ImportError:  # pragma: no cover
    sys.exit("netCDF4 is required: pip install netCDF4")

HOST = "https://data.israel-meteo-service.org/ims"
STD_LEVELS = ["925", "850", "700", "500", "300", "250"]

# Quantisation per output field base id: (scale, offset). Same as ECMWF.
QUANT = {
    "t2m": (0.01, 0), "rh2m": (0.01, 0), "u10": (0.01, 0), "v10": (0.01, 0),
    "gust": (0.01, 0), "tp": (0.01, 0), "tcc": (0.01, 0), "msl": (0.01, 1000),
    "cape": (0.5, 0), "t": (0.01, 0), "u": (0.01, 0), "v": (0.01, 0), "r": (0.01, 0),
    "gh": (0.1, 0),
}
UNITS = {
    "t2m": "°C", "rh2m": "%", "u10": "m/s", "v10": "m/s", "gust": "m/s", "tp": "mm",
    "tcc": "%", "msl": "hPa", "cape": "J/kg", "t": "°C", "u": "m/s", "v": "m/s",
    "r": "%", "gh": "dam",
}

# model -> raw variable name for each surface output field
ICON_SFC = {
    "t2m": "t_2m", "rh2m": "rh_2m", "u10": "u_10m", "v10": "v_10m",
    "gust": "gust10", "tp": "tot_prec", "tcc": "clct", "msl": "pres_msl", "cape": "cape_ml",
}
COSMO_SFC = {
    "t2m": "T_2M", "rh2m": "RELHUM_2M", "u10": "U_10M", "v10": "V_10M",
    "gust": "VMAX_10M", "tp": "TOT_PREC", "tcc": "CLCT", "msl": "PMSL", "cape": "CAPE_ML",
}
COSMO_PL = {"t": "T", "u": "U", "v": "V", "r": "RELHUM", "gh": "FI"}

# A run goes live as soon as these "core" surface files are on the portal (temperature +
# mean-sea-level pressure = the default view), even if other fields haven't been published yet;
# the rest are added on later polls. This makes a new run appear in real time while the portal
# is still filling in, instead of waiting for the last field file.
ICON_CORE = ["t_2m", "pres_msl"]
COSMO_CORE = ["T_2M", "PMSL"]

G = 9.80665  # m/s^2, for geopotential -> height


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _auth() -> tuple[str, str]:
    u, p = os.environ.get("IMS_USER"), os.environ.get("IMS_PASS")
    if not u or not p:
        sys.exit("Set IMS_USER and IMS_PASS in the environment (NTLM credentials).")
    return u, p


def curl(url: str, out: str | None, tries: int = 4) -> bytes | None:
    """NTLM GET. If out is given, stream to that file and return None; else return bytes."""
    u, p = _auth()
    base = ["curl", "-sS", "--ntlm", "--user", f"{u}:{p}", "--max-time", "600"]
    for i in range(tries):
        try:
            if out:
                r = subprocess.run(base + ["-o", out, "-w", "%{http_code}", url],
                                   capture_output=True, text=True)
                code = (r.stdout or "").strip()[-3:]
                if code == "200" and os.path.getsize(out) > 0:
                    return None
                err = f"HTTP {code}: {r.stderr.strip()}"
            else:
                r = subprocess.run(base + [url], capture_output=True)
                if r.returncode == 0 and r.stdout:
                    return r.stdout
                err = r.stderr.decode(errors="replace").strip()
        except Exception as e:  # noqa: BLE001
            err = str(e)
        time.sleep(2 ** i)
    raise RuntimeError(f"download failed {url}: {err}")


def listing(folder: str) -> str:
    return (curl(f"{HOST}/{folder}/", None) or b"").decode("utf-8", "replace")


def latest_run(folder: str, prefix: str, ext: str, need: list[str],
               core: list[str]) -> tuple[str, list[str]]:
    """Newest run id (YYYYMMDDHH) that has at least the `core` variable files, with the list of
    `need` files currently present for it. A complete run (all `need` present) always qualifies;
    so does a partially-published one whose core files are already up — so a new run goes live in
    real time and fills in on later polls, rather than waiting for the last field file.

    Logs the runs the portal lists and, for newer runs that aren't even core-ready yet, which
    files are still missing — so a stall can be told apart from a genuine completeness problem
    (e.g. a renamed field that would otherwise freeze us on an old run).
    """
    html = listing(folder)
    runs = sorted(set(re.findall(rf"{prefix}_(\d{{10}})_", html)), reverse=True)
    log(f"  {folder}: {len(runs)} run(s) listed; newest: {', '.join(runs[:6]) or '-'}")
    for run in runs:  # newest first — take the first run that is complete or core-ready
        present = [v for v in need if f"{prefix}_{run}_{v}{ext}" in html]
        missing = [v for v in need if v not in present]
        if not missing:
            return run, present
        if all(c in present for c in core):
            log(f"  {folder}: run {run} partial but core-ready — {len(present)}/{len(need)} "
                f"field(s) present; publishing now, rest to follow")
            return run, present
        log(f"  {folder}: run {run} not ready — {len(missing)}/{len(need)} file(s) missing: "
            f"{', '.join(missing[:8])}{' …' if len(missing) > 8 else ''}")
    if runs:
        run = runs[0]
        present = [v for v in need if f"{prefix}_{run}_{v}{ext}" in html]
        log(f"  {folder}: no core-ready run found; falling back to newest listed {run}")
        return run, present
    raise RuntimeError(f"no runs found in {folder}")


def published_have(out: str, subdir: str, run: str) -> set[str] | None:
    """The set of raw field files already published for `run` (from the per-run manifest's
    ims_have), or None if that run hasn't been published yet."""
    p = os.path.join(out, subdir, run, "manifest.json")
    if os.path.isfile(p):
        try:
            m = json.load(open(p))
            if m.get("runId") == run:
                return set(m.get("ims_have", []))
        except Exception:
            pass
    return None


def run_dt(run: str) -> dt.datetime:
    return dt.datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)


def rh_from(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    a, b = 17.625, 243.04
    return np.clip(100 * np.exp(a * td_c / (b + td_c) - a * t_c / (b + t_c)), 0, 100)


# ---- ICON (NetCDF) ------------------------------------------------------------------------

def fetch_icon(out: str, run: str | None, max_step: int, stride: int, tmp: str):
    folder, prefix, ext = "IMS_ICON", "IE", ".nc.bz2"
    need = list(dict.fromkeys(ICON_SFC.values()))
    explicit = run is not None
    if explicit:
        present = need
    else:
        run, present = latest_run(folder, prefix, ext, need, ICON_CORE)
    present_set = set(present)
    if not explicit:
        have = published_have(out, "ims-icon", run)
        if have is not None and have >= present_set:
            log(f"ICON run {run} already present with {len(have)} field(s) — up to date")
            return False
    complete = present_set >= set(need)
    log(f"ICON run {run} — {len(present_set)}/{len(need)} field(s) available"
        f"{' (complete)' if complete else ' (partial; will extend next poll)'}")
    grid = steps = None
    fields: dict[str, np.ndarray] = {}
    sel = None
    for fid, var in ICON_SFC.items():
        if var not in present_set:
            continue
        name = f"{prefix}_{run}_{var}{ext}"
        bz = os.path.join(tmp, name)
        nc = bz[:-4]
        log(f"  get {var}")
        curl(f"{HOST}/{folder}/{name}", bz)
        with open(bz, "rb") as fh, open(nc, "wb") as oh:
            oh.write(bz2.decompress(fh.read()))
        os.remove(bz)
        ds = netCDF4.Dataset(nc)
        lat = ds.variables["lat"][:].astype(float)
        lon = ds.variables["lon"][:].astype(float)
        tmin = ds.variables["time"][:].astype(float)  # minutes since run
        if grid is None:
            flip = lat[0] < lat[-1]
            hours = (tmin / 60.0).round().astype(int)
            keep = [i for i, h in enumerate(hours) if h <= max_step and h % stride == 0]
            steps = [int(hours[i]) for i in keep]
            sel = (keep, flip)
            dlat = abs(lat[1] - lat[0])
            dlon = abs(lon[1] - lon[0])
            grid = {"lat0": float(max(lat[0], lat[-1])), "lon0": float(min(lon[0], lon[-1])),
                    "dlat": -round(dlat, 6), "dlon": round(dlon, 6),
                    "nlat": int(lat.size), "nlon": int(lon.size)}
        keep, flip = sel
        # Index only the time axis: ICON fields carry a singleton `height` axis between
        # time and lat (dims (time, height, lat, lon)), so slicing [keep, :, :] would
        # leave lon unsliced and make the lat-reverse below hit `height` instead of lat.
        arr = np.ma.filled(ds.variables[var][keep].astype(np.float32), np.nan)
        while arr.ndim > 3:  # collapse height/depth singleton(s) -> (step, lat, lon)
            arr = arr[:, 0]
        if flip:
            arr = arr[:, ::-1, :]  # -> north-first, matching the manifest grid (dlat<0)
        ds.close(); os.remove(nc)
        fields[fid] = arr

    conv = convert_fields(fields)
    write_model(out, "ims-icon", "ICON-IL (ICON שמ״ט)", "0.025° (~2.5 ק״מ)",
                "השירות המטאורולוגי · ICON-IL", run_dt(run), run, steps, [], conv, grid,
                complete=complete, have=sorted(present_set))
    return True


# ---- COSMO (GRIB) -------------------------------------------------------------------------

def read_grib(path: str, levels: list[int] | None):
    """Return (grid, {stepHour: {level or None: 2d north-first array}}) for one grib file."""
    out: dict[int, dict] = {}
    grid = None
    with open(path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                step = int(eccodes.codes_get(gid, "step"))
                lev = int(eccodes.codes_get(gid, "level"))
                tol = eccodes.codes_get(gid, "typeOfLevel")
                is_pl = tol == "isobaricInhPa"
                if levels is not None and is_pl and lev not in levels:
                    continue
                ni = eccodes.codes_get(gid, "Ni"); nj = eccodes.codes_get(gid, "Nj")
                if grid is None:
                    la1 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                    lo1 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                    la2 = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
                    lo2 = eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees")
                    dla = eccodes.codes_get(gid, "jDirectionIncrementInDegrees")
                    dlo = eccodes.codes_get(gid, "iDirectionIncrementInDegrees")
                    jpos = eccodes.codes_get(gid, "jScansPositively")
                    grid = {"lat0": float(max(la1, la2)), "lon0": float(min(lo1, lo2)),
                            "dlat": -round(dla, 6), "dlon": round(dlo, 6),
                            "nlat": int(nj), "nlon": int(ni), "_jpos": int(jpos)}
                vals = eccodes.codes_get_values(gid).astype(np.float32).reshape(nj, ni)
                if grid["_jpos"]:  # stored south->north, flip to north-first
                    vals = vals[::-1, :]
                out.setdefault(step, {})[lev if is_pl else None] = vals
            finally:
                eccodes.codes_release(gid)
    if grid:
        grid.pop("_jpos", None)
    return grid, out


def fetch_cosmo(out: str, run: str | None, max_step: int, stride: int, levels: list[str], tmp: str):
    folder, prefix, ext = "IMS_COSMO", "C3", ".grb"
    want_lev = [int(x) for x in levels]
    need = list(COSMO_SFC.values()) + list(COSMO_PL.values())
    explicit = run is not None
    if explicit:
        present = need
    else:
        run, present = latest_run(folder, prefix, ext, need, COSMO_CORE)
    present_set = set(present)
    if not explicit:
        have = published_have(out, "ims-cosmo", run)
        if have is not None and have >= present_set:
            log(f"COSMO run {run} already present with {len(have)} field(s) — up to date")
            return False
    complete = present_set >= set(need)
    log(f"COSMO run {run} — {len(present_set)}/{len(need)} field(s) available"
        f"{' (complete)' if complete else ' (partial; will extend next poll)'}")
    grid = None
    raw: dict[str, dict] = {}

    def load(var, lv):
        nonlocal grid
        name = f"{prefix}_{run}_{var}{ext}"
        path = os.path.join(tmp, name)
        log(f"  get {var}")
        curl(f"{HOST}/{folder}/{name}", path)
        g, d = read_grib(path, lv)
        os.remove(path)
        if grid is None and g:
            grid = g
        return d

    sfc = {fid: load(var, None) for fid, var in COSMO_SFC.items() if var in present_set}
    pl = {fid: load(var, want_lev) for fid, var in COSMO_PL.items() if var in present_set}

    all_steps = sorted(set().union(*[set(d) for d in sfc.values() if d]))
    steps = [s for s in all_steps if s <= max_step and s % stride == 0]
    nlat, nlon = grid["nlat"], grid["nlon"]

    fields: dict[str, np.ndarray] = {}
    for fid, d in sfc.items():
        a = np.full((len(steps), nlat, nlon), np.nan, np.float32)
        for i, s in enumerate(steps):
            if s in d and None in d[s]:
                a[i] = d[s][None]
        fields[fid] = a
    for fid, d in pl.items():
        for lv in want_lev:
            a = np.full((len(steps), nlat, nlon), np.nan, np.float32)
            for i, s in enumerate(steps):
                if s in d and lv in d[s]:
                    a[i] = d[s][lv]
            fields[f"{fid}_{lv}"] = a

    conv = convert_fields(fields)
    write_model(out, "ims-cosmo", "COSMO-IL (COSMO שמ״ט)", "0.025° (~2.5 ק״מ)",
                "השירות המטאורולוגי · COSMO-IL", run_dt(run), run, steps,
                [str(x) for x in want_lev], conv, grid,
                complete=complete, have=sorted(present_set))
    return True


# ---- shared conversion + writing ----------------------------------------------------------

def convert_fields(fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """In-place unit conversions by field id; precip de-accumulated along axis 0."""
    out: dict[str, np.ndarray] = {}
    for k, a in fields.items():
        base = k.split("_")[0]
        if base == "t2m" or base == "t":
            out[k] = a - 273.15 if np.nanmax(a) > 100 else a  # K -> C if needed
        elif base == "msl":
            out[k] = a / 100.0 if np.nanmax(a) > 2000 else a  # Pa -> hPa
        elif base == "tp":
            d = np.diff(a, axis=0, prepend=a[:1])
            d[0] = 0
            out[k] = np.clip(d, 0, None)
        elif base == "gh":
            # COSMO FI is geopotential (m^2/s^2) at every level -> geopotential height in dam
            out[k] = a / G / 10.0
        else:
            out[k] = a
    return out


def write_model(out_root, subdir, model_name, resolution, source, run, run_id,
                steps, levels, fields, grid, complete=True, have=None):
    out = os.path.join(out_root, subdir)
    run_id = run_id  # YYYYMMDDHH
    out_dir = os.path.join(out, run_id)
    tmp_dir = out_dir + ".tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    entries = {}
    for k, arr in sorted(fields.items()):
        scale, offset = QUANT[k.split("_")[0]]
        q = np.round((arr - offset) / scale)
        q = np.where(np.isnan(arr), -32768, np.clip(q, -32767, 32767)).astype("<i2")
        q.tofile(os.path.join(tmp_dir, f"{k}.bin"))
        valid = ~np.isnan(arr)
        entries[k] = {
            "file": f"{run_id}/{k}.bin", "scale": scale, "offset": offset,
            "units": UNITS[k.split("_")[0]],
            "min": float(np.nanmin(arr)) if valid.any() else None,
            "max": float(np.nanmax(arr)) if valid.any() else None,
        }
    shutil.rmtree(out_dir, ignore_errors=True)
    os.rename(tmp_dir, out_dir)
    manifest = {
        "model": model_name, "resolution": resolution, "source": source,
        "run": run.strftime("%Y-%m-%dT%H:%MZ"), "runId": run_id,
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "grid": grid, "steps": steps, "levels": levels, "fields": entries,
        "complete": complete, "ims_have": sorted(have) if have else [],
    }
    # Per-run manifest (the run picker loads this), plus a `manifest.json` alias at the
    # model root that always points at the latest run (default load, back-compat).
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    # Keep the most recent IMS_KEEP_RUNS runs on disk; prune older ones, then write the
    # newest-first run index that the app offers in the run picker.
    keep = max(1, int(os.environ.get("IMS_KEEP_RUNS", "8")))
    run_ids = sorted((d for d in os.listdir(out)
                      if os.path.isdir(os.path.join(out, d)) and re.fullmatch(r"\d{10}", d)),
                     reverse=True)
    for rid in run_ids[keep:]:
        shutil.rmtree(os.path.join(out, rid), ignore_errors=True)
    kept = run_ids[:keep]
    runs = [{"runId": rid,
             "run": dt.datetime.strptime(rid, "%Y%m%d%H").strftime("%Y-%m-%dT%H:%MZ")}
            for rid in kept]
    with open(os.path.join(out, "runs.json"), "w") as fh:
        json.dump({"runs": runs}, fh, ensure_ascii=False)
    log(f"wrote {len(entries)} fields -> {out_dir}  ({len(steps)} steps, grid "
        f"{grid['nlat']}x{grid['nlon']}); keeping {len(kept)} run(s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["icon", "cosmo", "both"], default="both")
    ap.add_argument("--out", default="public/data")
    ap.add_argument("--run", help="YYYYMMDDHH; default latest run whose core fields are ready")
    ap.add_argument("--max-step", type=int, default=90)
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth hourly step")
    ap.add_argument("--levels", default=",".join(STD_LEVELS))
    ap.add_argument("--tmp", default=None)
    args = ap.parse_args()
    levels = [x for x in args.levels.split(",") if x]

    tmp = args.tmp or tempfile.mkdtemp(prefix="ims_")
    os.makedirs(tmp, exist_ok=True)
    # Fetch each model independently: a transient failure on one (e.g. the portal listing comes
    # back empty for ICON) must not take down the other. Only if every requested model fails do we
    # exit non-zero. On a partial/!total failure the already-written model(s) are kept, and in CI
    # the cached last-good data (see the workflow's "Restore IMS data" step) covers the rest.
    wanted = [m for m in ("icon", "cosmo") if args.model in (m, "both")]
    done, failed, changed_any = [], [], False
    try:
        for m in wanted:
            try:
                if m == "icon":
                    wrote = fetch_icon(args.out, args.run, args.max_step, args.stride, tmp)
                else:
                    wrote = fetch_cosmo(args.out, args.run, args.max_step, args.stride, levels, tmp)
                done.append(m)
                changed_any = changed_any or bool(wrote)
            except Exception as e:  # noqa: BLE001 - keep going so one model can't block the other
                failed.append(m)
                log(f"{m.upper()} fetch failed: {e}")
    finally:
        if not args.tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    log(f"IMS done: ok={done or '-'} failed={failed or '-'} changed={changed_any}")
    # Tell the workflow whether a new run was written, so a scheduled poll that found
    # nothing new can skip the (re)build + deploy. Push/dispatch rebuilds regardless.
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a") as fh:
            fh.write(f"changed={'true' if changed_any else 'false'}\n")
    if not done:
        raise SystemExit(f"all IMS fetches failed: {failed}")


if __name__ == "__main__":
    main()
