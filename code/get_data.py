"""Download the data the book needs that the repo does not ship.

    python code/get_data.py                   # New York weather, about 3 MB (needed from Chapter 4 on)
    python code/get_data.py --rebuild-counts  # optional: rebuild data/rides_zone_hourly.parquet from
                                              # raw TLC trip records (about 50 GB of downloads)

Weather: Open-Meteo (open-meteo.com), CC BY 4.0. Point 40.78 N, 73.97 W (Central Park), local time.
  - Historical Weather API (ERA5 reanalysis): what the weather was.
  - Previous Runs API: the forecast issued the day before ("previous_day1"), archived from 2022.
Trip counts: NYC Taxi and Limousine Commission (TLC) trip record data, published under New York
City's Open Data Law. See data/DATA.md.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request

import pandas as pd

from common import DATA, FIRST_HOUR, LAST_HOUR

LAT, LON, TZ = 40.78, -73.97, "America%2FNew_York"
WEATHER_START, WEATHER_END = "2019-01-01", "2026-11-30"


def fetch_json(url: str, tries: int = 8):
    """Open-Meteo's free API rate-limits bursts (HTTP 429), so back off and retry."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            if k == tries - 1:
                raise
            wait = min(10 * 2 ** k, 120)
            print(f"  {e}; retrying in {wait} s")
            time.sleep(wait)


def get_weather():
    print("Downloading New York weather from Open-Meteo ...")
    a = fetch_json("https://archive-api.open-meteo.com/v1/archive?"
                   f"latitude={LAT}&longitude={LON}&start_date={WEATHER_START}&end_date={WEATHER_END}"
                   f"&hourly=temperature_2m,precipitation,snowfall&timezone={TZ}")
    f = fetch_json("https://previous-runs-api.open-meteo.com/v1/forecast?"
                   f"latitude={LAT}&longitude={LON}&start_date=2022-01-01&end_date={WEATHER_END}"
                   f"&hourly=temperature_2m_previous_day1,precipitation_previous_day1&timezone={TZ}")
    wa = pd.DataFrame(a["hourly"])
    wf = pd.DataFrame(f["hourly"])
    w = wa.merge(wf, on="time", how="left")
    w["time"] = pd.to_datetime(w["time"])
    out = DATA / "weather_nyc.parquet"
    w.to_parquet(out, index=False)
    print(f"  wrote {out.relative_to(DATA.parent)}: {len(w):,} hours, {w.time.min()} to {w.time.max()}")


def rebuild_counts():
    """Rebuild the shipped hourly zone counts from raw TLC monthly files (yellow, green, fhvhv)."""
    import pyarrow.parquet as pq
    base = "https://d37ci6vzurychx.cloudfront.net/trip-data"
    cols = {"yellow": "tpep_pickup_datetime", "green": "lpep_pickup_datetime", "fhvhv": "pickup_datetime"}
    tmp = DATA / "_tlc_tmp.parquet"
    parts = []
    for kind, tcol in cols.items():
        for m in pd.period_range(FIRST_HOUR, LAST_HOUR, freq="M").astype(str):
            print(f"  {kind} {m}", flush=True)
            urllib.request.urlretrieve(f"{base}/{kind}_tripdata_{m}.parquet", tmp)
            t = pq.read_table(tmp, columns=[tcol, "PULocationID"]).to_pandas()
            t["hour_local"] = t[tcol].dt.floor("h")
            g = t.groupby(["hour_local", "PULocationID"]).size().rename("n").reset_index()
            g["mode"] = "app" if kind == "fhvhv" else "taxi"
            parts.append(g)
    tmp.unlink(missing_ok=True)
    d = pd.concat(parts)
    d = d[(d.hour_local >= FIRST_HOUR) & (d.hour_local <= LAST_HOUR)]
    d = d.pivot_table(index=["hour_local", "PULocationID"], columns="mode", values="n", aggfunc="sum")
    d = d.fillna(0).astype("int32").reset_index().rename(columns={"PULocationID": "zone"})
    d["zone"] = d.zone.astype("int16")
    d = d[["hour_local", "zone", "taxi", "app"]].sort_values(["hour_local", "zone"])
    out = DATA / "rides_zone_hourly_rebuilt.parquet"
    d.to_parquet(out, index=False, compression="zstd")
    print(f"  wrote {out.name}. TLC revises records when bases submit late, so totals can differ "
          "slightly from the shipped file (frozen on the date in data/DATA.md).")


def checksum(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild-counts", action="store_true", help="rebuild trip counts from raw TLC files")
    args = ap.parse_args()
    shipped = DATA / "rides_zone_hourly.parquet"
    if shipped.exists():
        print(f"Shipped counts: {shipped.name}  sha256 {checksum(shipped)[:16]}...")
    else:
        sys.exit("data/rides_zone_hourly.parquet is missing: clone the full repo (it ships with the data).")
    get_weather()
    if args.rebuild_counts:
        rebuild_counts()
