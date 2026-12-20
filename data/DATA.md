# Data

## rides_zone_hourly.parquet (shipped)

Hourly pickups in New York City by TLC taxi zone, 1 February 2019 to 31 October 2026.

| Column | Meaning |
|---|---|
| `hour_local` | Start of the pickup hour, New York local wall-clock time, as TLC records it |
| `zone` | TLC taxi zone (`LocationID`, 1–265; see `taxi_zone_lookup.csv`) |
| `taxi` | Yellow + green taxi pickups in that zone and hour |
| `app` | High-volume for-hire vehicle pickups (Uber, Lyft and, in 2019–21, Juno and Via) |

Only zone-hours with at least one pickup are stored, so a missing row means zero. 17,210,413 rows, about 38 MB.

**Source.** NYC Taxi and Limousine Commission (TLC), Trip Record Data (yellow, green and high-volume FHV trip records), nyc.gov/site/tlc/about/tlc-trip-record-data.page, downloaded 19 December 2026. Each trip is counted once, in the zone and hour of pickup. Records dated outside the month of their file were dropped.

**Terms.** Published by the City of New York under its Open Data Law (NYC Administrative Code §23-502(d)): public data sets are made available without any registration requirement, license requirement or restrictions on their use. Attribution: NYC Taxi and Limousine Commission.

**Frozen copy.** TLC revises records when bases submit trips late and publishes each month with about a two-month delay. This file is the version downloaded on the date above; `code/get_data.py --rebuild-counts` rebuilds it from the raw files (about 50 GB of downloads), and its totals can differ slightly.

**Clock changes.** Hours are local time with no time-zone offset. On the spring change (for example 9 March 2025) the 02:00 hour does not exist and shows almost no trips (85 app trips in 2025, probably a recording quirk); on the autumn change (2 November 2025) the 01:00 hour happens twice and both hours are counted together. Chapter 3 shows how to handle this.

## taxi_zone_lookup.csv (shipped)

TLC zone lookup: `LocationID`, `Borough`, `Zone`, `service_zone`. Source: TLC, same page. Zones 264 and 265 are "Unknown" and "Outside of NYC".

## weather_nyc.parquet (downloaded by `code/get_data.py`, not shipped)

Hourly weather at 40.78 N, 73.97 W (Central Park), local time, from Open-Meteo (open-meteo.com), CC BY 4.0:

- `temperature_2m`, `precipitation`, `snowfall`: what the weather was (Historical Weather API, ERA5 reanalysis), from 2019.
- `temperature_2m_previous_day1`, `precipitation_previous_day1`: the forecast made 24 hours before each hour (Previous Runs API); temperature from 2022, precipitation from 19 January 2024 (missing before). For target hours 00:00-17:00 these forecasts exist at 18:00 the day before; for 19:00-23:00 they are up to five hours fresher than a forecaster would have, a small approximation the book states.

Open-Meteo's free API is for non-commercial use; the script makes two requests.
