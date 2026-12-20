# Time-Series Forecasting: companion code

Companion code for *Time-Series Forecasting: Tomorrow's Number* by Sanjiv Kumar Jha (a Step by Step book, 2026). Every number and figure in the book is printed by a script here.

The running example: how many rides will New York need tomorrow, hour by hour? The data is hourly taxi and Uber/Lyft pickups for the 263 TLC location codes, February 2019 to October 2026, from NYC TLC trip records.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python code/get_data.py        # downloads New York weather (about 3 MB); the trip counts ship in data/
python code/spec_numbers.py    # cross-check of the headline numbers (about 30 s); add --fm for Chronos-3
python code/ch01.py            # one script per chapter
```

The notebooks in `notebooks/` mirror the scripts and were executed for the book; `python code/build_notebooks.py 1 2 ... 9` rebuilds them and rewrites `code/out/`. A laptop CPU is enough for every chapter. Most scripts run in under 5 minutes; Chapter 7 (pretraining a tiny model, three seeds) takes about 12 minutes and Chapter 8 about 7, and both download Chronos-3 models from Hugging Face once (Chapter 8 also Qwen3-Embedding-0.6B, about 1.2 GB, for text steering).

## Data

`data/rides_zone_hourly.parquet` (hourly pickups by zone) and `data/taxi_zone_lookup.csv` ship with the repo. They are published by the NYC Taxi and Limousine Commission under New York City's Open Data Law, which places no restrictions on their use. Weather comes from Open-Meteo (weather data by Open-Meteo.com, CC BY 4.0) and is downloaded by `code/get_data.py`; archived day-before forecasts start in 2022 for temperature and January 2024 for rain. Details, including how clock changes appear in the data, are in [data/DATA.md](data/DATA.md).

## Layout

| Path | What it holds |
|---|---|
| `code/common.py` | Data loading, the fixed train/test periods, issue-time features, baselines and metrics |
| `code/chNN.py` | One script per chapter |
| `code/bookstyle.py` | The figure style used in the book |
| `code/spec_numbers.py` | Cross-check of the headline numbers (its Chronos-3 rows predate cross_learning=False; the book uses the Chapter 7 and 8 outputs) |
| `code/out/` | Text output of each chapter (the numbers printed in the book) |
| `code/build_notebooks.py` | Builds and executes the notebooks |
| `notebooks/` | One notebook per chapter |

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The trip counts in `data/` are NYC TLC open data (no restrictions on use); weather data is by Open-Meteo.com (CC BY 4.0); Chronos-3 and Qwen3-Embedding-0.6B are downloaded from Hugging Face under the Apache License 2.0.
