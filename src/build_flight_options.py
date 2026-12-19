"""학습 구간에 등장한 IATA 코드용 라벨 JSON을 만든다.

앞 200_000행 flights.csv 와 OpenFlights airlines/airports 목록을 합친다.
산출: static/flight_options.json
"""

from __future__ import annotations

import csv
import json
import urllib.request
from io import StringIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "flights.csv"
OUT_PATH = ROOT / "static" / "flight_options.json"
CACHE_DIR = Path(r"E:\IT_SPACES\AI\.cache\tmp\openflights")

READ_ROWS = 200_000
AIRLINES_URL = "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airlines.dat"
AIRPORTS_URL = "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat"


def fetch_text(url: str, cache_name: str) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / cache_name
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path.read_text(encoding="utf-8")
    with urllib.request.urlopen(url, timeout=60) as response:
        text = response.read().decode("utf-8")
    cache_path.write_text(text, encoding="utf-8")
    return text


def read_openflights_airlines(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in csv.reader(StringIO(text)):
        if len(row) < 8:
            continue
        iata = (row[3] or "").strip()
        name = (row[1] or "").strip()
        if not iata or iata == "\\N" or len(iata) > 3:
            continue
        if name and name != "\\N":
            mapping[iata] = name
    return mapping


def read_openflights_airports(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in csv.reader(StringIO(text)):
        if len(row) < 14:
            continue
        name = (row[1] or "").strip()
        city = (row[2] or "").strip()
        country = (row[3] or "").strip()
        iata = (row[4] or "").strip()
        if not iata or iata == "\\N" or len(iata) != 3:
            continue
        place = city
        if country and country not in ("United States", "USA", "US"):
            place = f"{city}, {country}" if city else country
        elif city:
            place = city
        else:
            place = name
        if name and name != "\\N":
            label = f"{place} — {name} ({iata})" if place else f"{name} ({iata})"
        else:
            label = f"{place} ({iata})" if place else iata
        mapping[iata] = label
    return mapping


def airline_label(code: str, names: dict[str, str]) -> str:
    name = names.get(code)
    return f"{name} ({code})" if name else code


def airport_label(code: str, names: dict[str, str]) -> str:
    return names.get(code, code)


def main() -> None:
    frame = pd.read_csv(
        DATA_PATH,
        nrows=READ_ROWS,
        usecols=["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"],
    )
    airlines = sorted(frame["AIRLINE"].dropna().astype(str).str.strip().unique())
    airports = sorted(
        pd.unique(
            pd.concat([frame["ORIGIN_AIRPORT"], frame["DESTINATION_AIRPORT"]]).dropna().astype(str).str.strip()
        ).tolist()
    )

    airline_names = read_openflights_airlines(fetch_text(AIRLINES_URL, "airlines.dat"))
    airport_names = read_openflights_airports(fetch_text(AIRPORTS_URL, "airports.dat"))

    local_airlines = ROOT / "data" / "airlines.csv"
    local_airports = ROOT / "data" / "airports.csv"
    if local_airlines.is_file():
        ref = pd.read_csv(local_airlines)
        if {"IATA_CODE", "AIRLINE"}.issubset(ref.columns):
            for _, row in ref.iterrows():
                code = str(row["IATA_CODE"]).strip()
                airline_names[code] = str(row["AIRLINE"]).strip()
    if local_airports.is_file():
        ref = pd.read_csv(local_airports)
        if {"IATA_CODE", "AIRPORT", "CITY"}.issubset(ref.columns):
            for _, row in ref.iterrows():
                code = str(row["IATA_CODE"]).strip()
                city = str(row.get("CITY", "") or "").strip()
                name = str(row["AIRPORT"]).strip()
                state = str(row.get("STATE", "") or "").strip()
                place = f"{city}, {state}" if city and state else city or name
                airport_names[code] = f"{place} — {name} ({code})" if name else f"{place} ({code})"

    payload = {
        "source": "First 200,000 rows of flights.csv; names from OpenFlights with optional data/airlines.csv, airports.csv overrides.",
        "airlines": [{"code": code, "label": airline_label(code, airline_names)} for code in airlines],
        "airports": [{"code": code, "label": airport_label(code, airport_names)} for code in airports],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(payload['airlines'])} airlines, {len(payload['airports'])} airports)")


if __name__ == "__main__":
    main()