"""Fetch REAL forecast-error traces: archived NWP day-ahead-style forecasts
(open-meteo historical forecast API, best_match model) vs. ERA5 reanalysis actuals,
Berlin (DE market site), hourly, 2 years. Saves standardized error traces [T, 2]
(temperature, wind speed) to real_trace.npy + metadata json."""
import json, time, urllib.request
import numpy as np

LAT, LON = 52.52, 13.41
VARS = "temperature_2m,wind_speed_10m"
START, END = "2022-07-01", "2024-06-30"

def fetch(base):
    url = (f"{base}?latitude={LAT}&longitude={LON}&start_date={START}&end_date={END}"
           f"&hourly={VARS}")
    for a in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            print("retry", a, e); time.sleep(10)
    raise RuntimeError("fetch failed")

fc = fetch("https://historical-forecast-api.open-meteo.com/v1/forecast")
ac = fetch("https://archive-api.open-meteo.com/v1/archive")
tf, ta = fc["hourly"]["time"], ac["hourly"]["time"]
assert tf == ta, (len(tf), len(ta))
E = []
for v in ["temperature_2m", "wind_speed_10m"]:
    f = np.array(fc["hourly"][v], dtype=np.float64)
    a = np.array(ac["hourly"][v], dtype=np.float64)
    e = f - a
    m = np.isfinite(e)
    e[~m] = 0.0
    e = (e - e[m].mean()) / e[m].std()
    E.append(e.astype(np.float32))
    print(v, "n=", m.sum(), "std_raw=%.3f" % (f - a)[m].std())
E = np.stack(E, 1)
np.save("real_trace.npy", E)
json.dump({"site": [LAT, LON], "start": START, "end": END,
           "vars": ["temperature_2m", "wind_speed_10m"],
           "forecast_source": "open-meteo historical-forecast-api best_match",
           "actual_source": "ERA5 archive-api", "n": len(E)},
          open("real_trace_meta.json", "w"), indent=1)
print("saved", E.shape)
