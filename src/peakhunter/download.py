"""Fetch raw IESO and ECCC files to ``data/raw``.

Downloads are idempotent: an existing non-trivial file is left alone, so
re-running the pipeline is cheap and the network is hit once per artefact.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from . import config as C

_CA = os.environ.get("REQUESTS_CA_BUNDLE") or True
_HEADERS = {"User-Agent": "peak-hunter/1.0 (public-data research; contact via repo)"}
_MIN_BYTES = 2_000


def _get(url: str, dest: Path, min_bytes: int = _MIN_BYTES, timeout: int = 120) -> bool:
    """Download ``url`` to ``dest``. Returns True when ``dest`` holds data."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return True
    try:
        r = requests.get(url, headers=_HEADERS, timeout=timeout, verify=_CA)
    except requests.RequestException as exc:  # pragma: no cover - network
        print(f"  ! {dest.name}: {type(exc).__name__}", file=sys.stderr)
        return False
    if r.status_code != 200 or len(r.content) < min_bytes:
        print(f"  ! {dest.name}: http={r.status_code} bytes={len(r.content)}",
              file=sys.stderr)
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return True


# --------------------------------------------------------------------------
# IESO
# --------------------------------------------------------------------------
def fetch_ieso(first: int = C.FIRST_YEAR, last: int = C.LAST_YEAR) -> list[Path]:
    """Hourly Ontario demand and hourly energy price, one CSV per year."""
    jobs: list[tuple[str, Path]] = []
    for year in range(first, last + 1):
        jobs.append((C.IESO_DEMAND_URL.format(year=year),
                     C.RAW_IESO / f"demand_{year}.csv"))
        jobs.append((C.IESO_HOEP_URL.format(year=year),
                     C.RAW_IESO / f"hoep_{year}.csv"))
    for year in range(max(first, C.ICIDEMAND_FIRST_YEAR), last + 1):
        jobs.append((C.IESO_ICIDEMAND_URL.format(year=year),
                     C.RAW_IESO / f"icidemand_{year}.csv"))
    for name, url in C.IESO_GA_WORKBOOKS.items():
        jobs.append((url, C.RAW_IESO / name))

    ok: list[Path] = []
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_get, u, d): d for u, d in jobs}
        for fut in cf.as_completed(futures):
            dest = futures[fut]
            if fut.result():
                ok.append(dest)
    print(f"IESO: {len(ok)}/{len(jobs)} files present")
    return sorted(ok)


# --------------------------------------------------------------------------
# ECCC hourly weather
# --------------------------------------------------------------------------
def _now_lst() -> datetime:
    """The current time on ECCC's clock: local standard time (UTC-5) all year."""
    return datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=5)


def _temperature_readings(path: Path, now: datetime | None = None) -> tuple[int, int]:
    """Count ``(hours with a temperature, hours that have already happened)``.

    ECCC serves one row per hour for the whole month, even for the month in
    progress, so the hours still to come are blank. Only rows stamped at or
    before ``now`` count towards the total. Without that, the current month
    always looks mostly empty and a fresh download throws it away.
    """
    import csv

    now = now or _now_lst()
    filled = elapsed = 0
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            reader = csv.DictReader(fh)
            names = reader.fieldnames or []
            col = next((c for c in names if c.strip().startswith("Temp (")), None)
            when = next((c for c in names if c.strip().startswith("Date/Time")), None)
            if not col:
                return 0, 0
            for row in reader:
                stamp = (row.get(when) or "").strip() if when else ""
                try:
                    if datetime.strptime(stamp[:16], "%Y-%m-%d %H:%M") > now:
                        continue  # an hour that has not happened yet
                except ValueError:
                    pass
                elapsed += 1
                try:
                    float((row.get(col) or "").strip())
                    filled += 1
                except ValueError:
                    pass
    except Exception:
        return 0, 0
    return filled, elapsed


def _has_temperatures(path: Path, min_share: float = 0.5,
                      now: datetime | None = None) -> bool:
    """True when most of the hours so far carry a temperature reading.

    A station that was not reporting still returns a full CSV header and one
    row per hour, with every field after the timestamp blank. Those files run
    to tens of kilobytes, so a size floor passes them and the resulting panel
    silently loses whole years. The content has to be checked, and only
    against hours that have already happened.
    """
    filled, elapsed = _temperature_readings(path, now)
    return elapsed > 0 and filled / elapsed >= min_share


def _fetch_station_month(station: C.Station, year: int, month: int) -> Path | None:
    """Try each candidate ID for one station-month and keep the best file.

    ECCC retires and re-issues station IDs, so the ID that serves 2020 often
    returns empty rows for 2005. Candidates are tried in order and the first
    one that is mostly filled wins. If none is, the candidate with the most
    readings is kept (a station that changed ID part-way through the month,
    say), and the month is dropped only when no candidate has a single
    reading. An existing file is never deleted because a download failed.
    """
    dest = C.RAW_WEATHER / f"{station.name}_{year}_{month:02d}.csv"
    if dest.exists() and _has_temperatures(dest):
        return dest
    downloaded: list[Path] = []
    best: Path | None = None
    best_filled = 0
    for sid in station.candidates:
        part = dest.with_name(f"{dest.stem}.{sid}.part")
        if part.exists():
            part.unlink()
        url = C.ECCC_URL.format(station=sid, year=year, month=month)
        if not _get(url, part, min_bytes=1_000, timeout=90):
            continue
        downloaded.append(part)
        if _has_temperatures(part):
            best = part
            break
        filled, _ = _temperature_readings(part)
        if filled > best_filled:
            best, best_filled = part, filled
    for part in downloaded:
        if part is not best and part.exists():
            part.unlink()
    if best is not None:
        best.replace(dest)
        return dest
    if not downloaded:  # network trouble: leave whatever is already there
        return dest if dest.exists() and _temperature_readings(dest)[0] else None
    if dest.exists():
        dest.unlink()
    return None


def fetch_weather(first: int = C.FIRST_YEAR, last: int = C.LAST_YEAR) -> int:
    """Hourly observations for every station-month in the study window."""
    jobs = [
        (s, y, m)
        for s in C.STATIONS
        for y in range(first, last + 1)
        for m in range(1, 13)
    ]
    done = 0
    with cf.ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(_fetch_station_month, *j) for j in jobs]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            if fut.result():
                done += 1
            if i % 200 == 0:
                print(f"  weather {i}/{len(jobs)} ({done} with data)", flush=True)
    print(f"ECCC: {done}/{len(jobs)} station-months with data")
    return done


def fetch_fuelmix(first: int = 2011, last: int = C.LAST_YEAR) -> int:
    """Hourly generator output by fuel type, for the emissions co-benefit."""
    jobs = [
        (C.IESO_FUELMIX_URL.format(year=y), C.RAW_IESO / f"fuelmix_{y}.xml")
        for y in range(first, last + 1)
    ]
    ok = 0
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for fut in cf.as_completed([pool.submit(_get, u, d, 50_000, 180)
                                    for u, d in jobs]):
            ok += bool(fut.result())
    print(f"fuel mix: {ok}/{len(jobs)} years")
    return ok


def main() -> None:
    fetch_ieso()
    fetch_fuelmix()
    fetch_weather()


if __name__ == "__main__":
    main()
