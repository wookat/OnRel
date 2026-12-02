"""Fetch public USGS streamflow gauges and archived Open-Meteo NWP forecast traces."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

USGS_GAUGE_COORDS: dict[str, tuple[float, float]] = {
    "12167000": (48.26, -122.05),   # NF Stillaguamish River nr Arlington, WA
    "11532500": (41.79, -124.08),   # Smith River nr Crescent City, CA
    "12134500": (47.86, -121.70),   # Skykomish River nr Gold Bar, WA
    "14301000": (45.70, -123.75),   # Nehalem River nr Foss, OR
}


def _fetch_json(url: str, retries: int = 5) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OnRel-Research/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except Exception as exc:
            if attempt + 1 == retries:
                raise
            print(f"[retry {attempt + 1}/{retries}] {exc}")
            time.sleep(5)
    raise RuntimeError("Unreachable")


def fetch_usgs_gauge_csv(
    site_id: str,
    output_csv: Path,
    start_date: str = "2021-04-01",
    end_date: str = "2026-06-30",
    coords: tuple[float, float] | None = None,
) -> Path:
    """Download hourly USGS discharge + Open-Meteo issue-time day-ahead forecasts."""
    lat, lon = coords or USGS_GAUGE_COORDS[site_id]
    flow_by_hour: dict[dt.datetime, list[float]] = {}
    cur = dt.date.fromisoformat(start_date)
    end = dt.date.fromisoformat(end_date)

    while cur < end:
        nxt = min(cur + dt.timedelta(days=180), end)
        url = (
            "https://waterservices.usgs.gov/nwis/iv/?format=json"
            f"&sites={site_id}&startDT={cur}T00:00Z&endDT={nxt}T00:00Z&parameterCd=00060"
        )
        payload = _fetch_json(url)
        values = payload["value"]["timeSeries"][0]["values"][0]["value"]
        for item in values:
            val = float(item["value"])
            if val < 0:
                continue
            stamp = dt.datetime.fromisoformat(item["dateTime"]).astimezone(dt.timezone.utc)
            hour = stamp.replace(minute=0, second=0, microsecond=0)
            flow_by_hour.setdefault(hour, []).append(val)
        cur = nxt

    hourly_flow = {k: sum(v) / len(v) for k, v in flow_by_hour.items()}
    fc_url = (
        "https://previous-runs-api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        "&hourly=precipitation_previous_day1,temperature_2m_previous_day1"
        f"&start_date={start_date}&end_date={end_date}&timezone=UTC"
    )
    fc_payload = _fetch_json(fc_url)["hourly"]
    hourly_fc: dict[dt.datetime, tuple[float, float]] = {}
    for t_str, precip, temp in zip(
        fc_payload["time"],
        fc_payload["precipitation_previous_day1"],
        fc_payload["temperature_2m_previous_day1"],
    ):
        if precip is not None and temp is not None:
            stamp = dt.datetime.fromisoformat(t_str).replace(tzinfo=dt.timezone.utc)
            hourly_fc[stamp] = (float(precip), float(temp))

    common_hours = sorted(set(hourly_flow) & set(hourly_fc))
    rows: list[list[object]] = []
    prev_hour: dt.datetime | None = None
    for h in common_hours:
        if prev_hour is not None:
            gap_hours = int((h - prev_hour).total_seconds() // 3600)
            for offset in range(1, gap_hours):
                fill_h = prev_hour + dt.timedelta(hours=offset)
                rows.append([fill_h.isoformat(), *rows[-1][1:]])
        precip, temp = hourly_fc[h]
        rows.append([h.isoformat(), precip, temp, hourly_flow[h]])
        prev_hour = h

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "precip_fc", "temp_fc", "flow"])
        writer.writerows(rows)
    return output_csv


def fetch_berlin_nwp_error_trace(
    output_dir: Path,
    start_date: str = "2022-07-01",
    end_date: str = "2024-06-30",
    lat: float = 52.52,
    lon: float = 13.41,
) -> Path:
    """Download archived Open-Meteo day-ahead forecasts minus ERA5 actuals (Berlin)."""
    variables = "temperature_2m,wind_speed_10m"
    fc = _fetch_json(
        f"https://historical-forecast-api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&hourly={variables}"
    )
    ac = _fetch_json(
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&hourly={variables}"
    )
    if fc["hourly"]["time"] != ac["hourly"]["time"]:
        raise RuntimeError("Timestamp mismatch between Open-Meteo forecast and ERA5 archive.")

    channels: list[np.ndarray] = []
    for var in ("temperature_2m", "wind_speed_10m"):
        f_arr = np.asarray(fc["hourly"][var], dtype=np.float64)
        a_arr = np.asarray(ac["hourly"][var], dtype=np.float64)
        err = f_arr - a_arr
        finite = np.isfinite(err)
        err[~finite] = 0.0
        err = (err - err[finite].mean()) / err[finite].std()
        channels.append(err.astype(np.float32))

    trace = np.stack(channels, axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    npy_path = output_dir / "nwp_error_trace_berlin.npy"
    meta_path = output_dir / "nwp_error_trace_berlin_meta.json"
    np.save(npy_path, trace)
    meta_path.write_text(
        json.dumps(
            {
                "site": [lat, lon],
                "start": start_date,
                "end": end_date,
                "variables": ["temperature_2m", "wind_speed_10m"],
                "forecast_source": "open-meteo historical-forecast-api best_match",
                "actual_source": "ERA5 archive-api",
                "num_hours": int(len(trace)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return npy_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public hydrology gauges and NWP error traces.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--gauges", nargs="*", default=list(USGS_GAUGE_COORDS))
    parser.add_argument("--skip-nwp", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    for site_id in args.gauges:
        target = out_root / "hydrology" / f"hydro_{site_id}.csv"
        print(f"Fetching USGS gauge {site_id} -> {target}")
        fetch_usgs_gauge_csv(site_id, target)

    if not args.skip_nwp:
        nwp_path = fetch_berlin_nwp_error_trace(out_root / "nwp_replay")
        print(f"Saved NWP error trace -> {nwp_path}")


if __name__ == "__main__":
    main()
