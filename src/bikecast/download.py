"""Download every raw input file. Files that already exist are skipped.

Usage:
    python -m bikecast.download --first 2019-08 --last 2026-04
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd
import requests

from bikecast import config


def _fetch(url: str, target: Path, timeout: int = 120) -> None:
    if target.exists():
        print(f"  skip {target.name} (exists)")
        return
    print(f"  get  {target.name}")
    tmp = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            f.writelines(r.iter_content(chunk_size=1 << 20))
    tmp.replace(target)


def _extract_geojson(zip_path: Path, target: Path) -> None:
    if target.exists():
        return
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".geojson"))
        target.write_bytes(z.read(name))


def monthly_files(first: str, last: str) -> list[str]:
    months = pd.date_range(first, last, freq="MS")
    return [m.strftime("data-%Y-%m.csv") for m in months]


def download_all(first: str = config.FIRST_MONTH, last: str = config.LAST_MONTH) -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("AWV monthly counts")
    for name in monthly_files(first, last):
        _fetch(config.AWV_BASE_URL + name, config.RAW_DIR / name)

    print("Context data")
    for name, url in config.SOURCES.items():
        _fetch(url, config.RAW_DIR / name)
    _extract_geojson(config.RAW_DIR / "sectors.geojson.zip", config.RAW_DIR / "sectors.geojson")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", default=config.FIRST_MONTH)
    p.add_argument("--last", default=config.LAST_MONTH)
    a = p.parse_args()
    download_all(a.first, a.last)


if __name__ == "__main__":
    main()
