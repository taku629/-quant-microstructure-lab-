#!/usr/bin/env python
"""Fetch Tardis.dev free files (first day of each month) for a later-regime test.

No API key is used: Tardis.dev serves the first day of each month without one.
Anonymous downloads are limited per network. When the server answers code 277
("data transfer limit"), this script stops at once and prints how long the
server asks to wait, instead of retrying.

Files go to the git-ignored ``data/raw/tardis/`` tree. Each one gets a line
in ``data/raw/tardis/manifest.csv`` with its URL, size and SHA-256, so a
later phase can verify that it reads the same bytes. Files already present
are skipped, so the script can be rerun to resume.

Usage (from the repository root, e.g. on your own WSL2 machine):

    python scripts/fetch_tardis_free.py --dry-run
    python scripts/fetch_tardis_free.py
    python scripts/fetch_tardis_free.py --symbols BTCUSDT SOLUSDT --start 2024-04 --end 2025-03

Defaults: binance-futures, ``book_ticker`` and ``trades``, the nine Phase 14
contracts, 2024-04 … 2026-12. That is up to 594 files; the free quota will
probably stop the run well before the end. Rerun later to continue.
``book_ticker`` is asked for, not ``quotes``. Tardis.dev's binance-futures
``quotes`` file for BTCUSDT 2024-04-01 has gaps of at least 51 ms between
updates (median 52 ms), so it is a ~50 ms snapshot feed, not tick-by-tick
(docs/data-source.md). Nothing here is an analysis: no statistic is computed
on the files.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qml import data  # noqa: E402

PHASE14_SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
                   "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT"]


class QuotaExhausted(RuntimeError):
    """The server refused with code 277 (data transfer limit)."""

    def __init__(self, retry_after_s: float | None, body: str):
        self.retry_after_s = retry_after_s
        super().__init__(body)


def parse_quota_refusal(status: int, body: str) -> float | None:
    """Return the wait in seconds if ``body`` is a code-277 refusal, else None."""
    if status != 429:
        return None
    try:
        j = json.loads(body)
    except ValueError:
        return None
    if j.get("code") != 277:
        return None
    return float(j.get("retryAfterSeconds", float("nan")))


def months(start: str, end: str) -> list[dt.date]:
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    out = []
    while (y, m) <= (ye, me):
        out.append(dt.date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def fetch_one(url: str, dest: Path, max_retries: int = 6, backoff_s: float = 20.0) -> None:
    import requests

    tmp = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(max_retries):
        with requests.get(url, stream=True, timeout=300, allow_redirects=True) as r:
            if r.status_code == 429:
                body = r.text
                wait = parse_quota_refusal(429, body)
                if wait is not None:
                    raise QuotaExhausted(wait, body)
                time.sleep(backoff_s * (attempt + 1))  # short-term rate limit
                continue
            if r.status_code != 200:
                raise RuntimeError(f"GET {url} -> HTTP {r.status_code}: {r.text[:300]}")
            with open(tmp, "wb") as f:
                f.writelines(r.iter_content(1 << 20))
        tmp.rename(dest)
        return
    raise RuntimeError(f"GET {url} still rate-limited after {max_retries} attempts")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exchange", default="binance-futures")
    p.add_argument("--data-types", nargs="+", default=["book_ticker", "trades"])
    p.add_argument("--symbols", nargs="+", default=PHASE14_SYMBOLS)
    p.add_argument("--start", default="2024-04", help="first month, YYYY-MM")
    p.add_argument("--end", default="2026-12", help="last month, YYYY-MM")
    p.add_argument("--root", default=str(ROOT / "data"))
    p.add_argument("--dry-run", action="store_true", help="list the files, download nothing")
    a = p.parse_args(argv)

    root = Path(a.root)
    manifest = root / "raw" / "tardis" / "manifest.csv"
    jobs = [(d, s, t) for d in months(a.start, a.end) for s in a.symbols for t in a.data_types]
    print(f"{len(jobs)} files: {a.exchange} {a.data_types}, {len(a.symbols)} symbols, "
          f"{a.start} … {a.end}")
    if a.dry_run:
        for d, s, t in jobs:
            print(data.dataset_url(a.exchange, t, d, s))
        return 0

    manifest.parent.mkdir(parents=True, exist_ok=True)
    new_manifest = not manifest.exists()
    n_new = n_skip = 0
    with open(manifest, "a", newline="") as mf:
        w = csv.writer(mf)
        if new_manifest:
            w.writerow(["url", "path", "bytes", "sha256", "downloaded_utc"])
        for d, s, t in jobs:
            dest = data.raw_path(root, a.exchange, t, d, s)
            if dest.exists() and dest.stat().st_size > 0:
                n_skip += 1
                continue
            url = data.dataset_url(a.exchange, t, d, s)
            try:
                fetch_one(url, dest)
            except QuotaExhausted as e:
                hours = (e.retry_after_s or float("nan")) / 3600
                print(f"\nQuota exhausted at {url}\n  server asks to wait {hours:.1f} h. "
                      f"Downloaded {n_new} new files this run ({n_skip} already present). "
                      f"Rerun later to resume.")
                return 2
            size = dest.stat().st_size
            w.writerow([url, str(dest.relative_to(root)), size, data.sha256(dest),
                        dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")])
            mf.flush()
            n_new += 1
            print(f"[{n_new + n_skip}/{len(jobs)}] {s} {t} {d}: {size / 1e6:.1f} MB", flush=True)
    print(f"Done: {n_new} new, {n_skip} already present. Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
