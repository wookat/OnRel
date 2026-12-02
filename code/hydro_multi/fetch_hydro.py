"""Build the hydrology third-domain dataset for paper A.
Target: hourly-mean streamflow, USGS 12167000 (NF Stillaguamish nr Arlington, WA).
Covariates: REAL issue-time day-ahead NWP forecasts (Open-Meteo previous-runs,
previous_day1) of precipitation and 2m temperature at the basin.
Output: hydro.csv with columns [date, precip_fc, temp_fc, flow] (EPF layout:
covariates first via load_market-style reorder is handled by the run script).
"""
import csv, datetime as dt, json, sys, urllib.request

import os
LAT=float(os.environ.get("HLAT",48.26)); LON=float(os.environ.get("HLON",-122.05))
SITE=os.environ.get("HSITE","12167000")
OUT=os.environ.get("HOUT","hydro.csv")
START, END = "2021-04-01", "2026-06-30"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def fetch_flow():
    vals = {}
    s = dt.date.fromisoformat(START)
    e = dt.date.fromisoformat(END)
    cur = s
    while cur < e:
        nxt = min(cur + dt.timedelta(days=180), e)
        url = ("https://waterservices.usgs.gov/nwis/iv/?format=json"
               f"&sites={SITE}&startDT={cur}T00:00Z&endDT={nxt}T00:00Z"
               "&parameterCd=00060")
        j = get(url)
        ts = j["value"]["timeSeries"][0]["values"][0]["value"]
        for v in ts:
            t = v["dateTime"]  # includes offset
            x = float(v["value"])
            if x < 0:
                continue
            # bucket to UTC hour
            d = dt.datetime.fromisoformat(t)
            d = d.astimezone(dt.timezone.utc).replace(minute=0, second=0,
                                                      microsecond=0)
            vals.setdefault(d, []).append(x)
        print("flow", cur, nxt, len(vals), flush=True)
        cur = nxt
    return {k: sum(v) / len(v) for k, v in vals.items()}


def fetch_fc():
    url = ("https://previous-runs-api.open-meteo.com/v1/forecast?"
           f"latitude={LAT}&longitude={LON}"
           "&hourly=precipitation_previous_day1,temperature_2m_previous_day1"
           f"&start_date={START}&end_date={END}&timezone=UTC")
    j = get(url)
    h = j["hourly"]
    out = {}
    for t, p, tm in zip(h["time"], h["precipitation_previous_day1"],
                        h["temperature_2m_previous_day1"]):
        if p is None or tm is None:
            continue
        d = dt.datetime.fromisoformat(t).replace(tzinfo=dt.timezone.utc)
        out[d] = (p, tm)
    print("fc hours", len(out), flush=True)
    return out


def main():
    flow = fetch_flow()
    fc = fetch_fc()
    hours = sorted(set(flow) & set(fc))
    # keep the longest run without gaps > 3h, filling small gaps by carry-forward
    print("common hours", len(hours), hours[0], hours[-1])
    rows = []
    prev = None
    for h in hours:
        if prev is not None:
            gap = int((h - prev).total_seconds() // 3600)
            for g in range(1, gap):
                hh = prev + dt.timedelta(hours=g)
                rows.append([hh.isoformat(), *rows[-1][1:]])  # carry forward
        p, tm = fc[h]
        rows.append([h.isoformat(), p, tm, flow[h]])
        prev = h
    print("rows with fill", len(rows))
    with open(sys.argv[1] if len(sys.argv) > 1 else OUT, "w") as f:
        w = csv.writer(f)
        w.writerow(["date", "precip_fc", "temp_fc", "flow"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
