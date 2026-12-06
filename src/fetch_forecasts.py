"""Download ERCOT's archived load, wind and solar forecasts as they stood before 9 AM.

Demand side: load, wind and solar forecasts. Supply side, added to explain price
spikes (see reports/spike_diagnostics/spikechanges_writeup.md): the generation
capacity forecast from the Short-Term System Adequacy report and the forecast MW
of resources on outage.

For every forecast origin day D, this keeps the last vintage of each report posted
at or before 09:00 Central on D, and stores only the rows for delivery days D+1 and
D+2. That is the information a forecaster would have had at the proposal's 9 AM
cutoff, so later features can be joined without leaking the future.

Requires ERCOT_API_USERNAME, ERCOT_API_PASSWORD and ERCOT_PUBLIC_API_SUBSCRIPTION_KEY
in the environment or in .env. Output goes to data/raw/forecast_<name>_<year>.parquet,
one file per year, and years whose file already exists are skipped so an interrupted
run can resume.
"""

import io
import re
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from gridstatus.ercot_api.ercot_api import PUBLIC_BASE_URL, ErcotAPI

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CUTOFF_HOUR = 9

def column(*names):
    """Use the first of `names` present; reports renamed columns over the years."""
    def pick(df):
        for n in names:
            if n in df.columns:
                return df[n]
        raise KeyError(f"none of {names} in {list(df.columns)}")
    return pick


def total(name):
    """System total `name`, or the sum of its four zone columns `<name>Zone*` (from mid-2022)."""
    def pick(df):
        if name in df.columns:
            return df[name]
        zones = [c for c in df.columns if c.startswith(f"{name}Zone")]
        if len(zones) != 4:
            raise KeyError(f"expected 4 zone columns for {name}, found {zones}")
        return df[zones].sum(axis=1)
    return pick


# report id -> (short name, function returning the system-wide value)
REPORTS = {
    "np3-565-cd": ("load", column("SystemTotal")),
    "np4-732-cd": ("wind", column("STWPF_SYSTEM_WIDE")),
    "np4-737-cd": ("solar", column("STPPF_SYSTEM_WIDE")),
    # Short-Term System Adequacy: generation capacity expected to be available each
    # hour. For future days most units have no committed schedule yet, so about a
    # third of capacity is reported as "offline available"; the total is online plus
    # offline-available capacity (close to the AvailCapGen column added in 2022).
    # Columns were renamed in 2022 (TotalCapGenRes -> CapGenResTotal, etc.).
    "np3-763-cd": ("capacity", lambda df: column("CapGenResTotal", "TotalCapGenRes")(df)
                   + column("OfflineAvailableMWTotal", "OfflineAvailableMW")(df)),
    # Hourly Resource Outage Capacity: MW of resources on outage, mostly thermal
    # (it excludes wind and solar, new equipment and mothballed units).
    "np3-233-cd": ("outage", total("TotalResourceMW")),
}


def list_archives(api, emil, year):
    rows = []
    for month in range(1, 13):
        start = pd.Timestamp(year, month, 1)
        end = start + pd.offsets.MonthBegin(1)
        page, pages = 1, 1
        while page <= pages:
            resp = api.make_api_call(
                f"{PUBLIC_BASE_URL}/archive/{emil}",
                api_params={
                    "postDatetimeFrom": start.strftime("%Y-%m-%dT%H:%M:%S"),
                    "postDatetimeTo": end.strftime("%Y-%m-%dT%H:%M:%S"),
                    "size": 1000,
                    "page": page,
                },
            )
            pages = resp["_meta"]["totalPages"]
            rows += [(a["docId"], a["postDatetime"]) for a in resp["archives"]]
            page += 1
    df = pd.DataFrame(rows, columns=["doc_id", "posted"])
    df["posted"] = pd.to_datetime(df["posted"], format="ISO8601")
    return df


def pick_vintages(archives):
    """Keep, for each origin day, the last posting at or before the 9 AM cutoff."""
    a = archives.copy()
    a["origin"] = a["posted"].dt.normalize()
    a = a[a["posted"] <= a["origin"] + pd.Timedelta(hours=CUTOFF_HOUR)]
    return a.sort_values("posted").groupby("origin").tail(1).set_index("doc_id")


def download(api, emil, doc_ids, batch_size=1000):
    """Bulk-download documents in batches; returns {doc_id: csv bytes}.

    Some products allow fewer documents per request (NP3-763-CD allows 50). When
    ERCOT rejects a batch as too large, its error message states the limit, and
    the batch is retried at that size.
    """
    out = {}
    i = 0
    while i < len(doc_ids):
        batch = [str(d) for d in doc_ids[i : i + batch_size]]
        try:
            blob = api.make_api_call(
                f"{PUBLIC_BASE_URL}/archive/{emil}/download",
                api_params={"docIds": batch},
                parse_json=False,
                method="POST",
            )
        except requests.HTTPError as e:
            limit = re.search(r"maximum number allowed .*\((\d+)\)", e.response.text)
            if e.response.status_code != 400 or not limit or int(limit.group(1)) >= batch_size:
                raise
            batch_size = int(limit.group(1))
            print(f"{emil}: batch limit is {batch_size} documents", flush=True)
            continue
        i += len(batch)
        with zipfile.ZipFile(io.BytesIO(blob)) as outer:
            for name in outer.namelist():
                with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                    out[int(name.split(".")[0])] = inner.read(inner.namelist()[0])
    return out


def parse(raw, value, origin):
    df = pd.read_csv(io.BytesIO(raw))
    if "InUseFlag" in df.columns:
        df = df[df["InUseFlag"] == "Y"]
    date_col = next(c for c in ["DeliveryDate", "DELIVERY_DATE", "Date"] if c in df.columns)
    hour_col = "HourEnding" if "HourEnding" in df.columns else "HOUR_ENDING"
    # The repeated 1-2 AM hour on the November DST change is flagged "Y"; drop it
    # so every day indexes hours 1-24 the same way the price data does. The outage
    # report has no DST flag; duplicates there are removed below instead.
    if "DSTFlag" in df.columns:
        df = df[df["DSTFlag"] != "Y"]
    out = pd.DataFrame(
        {
            "origin": origin,
            "date": pd.to_datetime(df[date_col], format="%m/%d/%Y"),
            "hour": df[hour_col].astype(str).str.split(":").str[0].astype(int),
            "value": value(df).astype(float),
        }
    )
    horizon = (out["date"] - origin).dt.days
    out = out[horizon.isin([1, 2])]
    if "DSTFlag" not in df.columns:
        out = out.drop_duplicates(["date", "hour"], keep="first")
    return out


def fetch_year(api, emil, year):
    name, value = REPORTS[emil]
    path = RAW / f"forecast_{name}_{year}.parquet"
    if path.exists():
        return
    vintages = pick_vintages(list_archives(api, emil, year))
    docs = download(api, emil, vintages.index.tolist())
    missing = set(vintages.index) - set(docs)
    if missing:
        print(f"{name} {year}: {len(missing)} documents missing from download")
    frames = [parse(raw, value, vintages.loc[d, "origin"]) for d, raw in docs.items()]
    pd.concat(frames).sort_values(["origin", "date", "hour"]).to_parquet(path)
    print(f"{name} {year}: {len(frames)} origin days", flush=True)


def main(years):
    load_dotenv()
    RAW.mkdir(parents=True, exist_ok=True)
    api = ErcotAPI(sleep_seconds=1.0)
    for emil in REPORTS:
        for year in years:
            # The API occasionally fails a request several times in a row; wait and
            # try the year again before giving up.
            for attempt in range(3):
                try:
                    fetch_year(api, emil, year)
                    break
                except RuntimeError as e:
                    if attempt == 2:
                        raise
                    print(f"{emil} {year}: {e}; retrying in 60 s", flush=True)
                    time.sleep(60)


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or list(range(2019, 2026))
    main(years)
