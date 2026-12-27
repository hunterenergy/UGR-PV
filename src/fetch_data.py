"""Prepare data/ from GEFCom2014-S and the two public repositories used in the paper.

Use --australia-zip for a local copy of the original Elsevier supplementary archive.
For offline use, place station01.csv, station04.csv, a.csv, b.csv and met.csv in
data/pv_real/ and supply the archive or an existing solar.csv.gz. Existing files
are checked and never overwritten. See SOURCES for the original filenames.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import urllib.request
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "https://ars.els-cdn.com/content/image/1-s2.0-S0169207016000133-mmc1.zip"
ARCHIVE_SHA = "d68d957270edd93b26a37d0f9b5e901f942abdf34c75eacbe14e417beb16e154"
# Each entry identifies a repository, a path and the exact SHA-256 of the data.
# A repository update cannot silently change the observations or evaluation dates.
CN = "zhy76969-afk/regional-pv-power-dataset"
RO = "upb-nlp/PV-Generation-Dataset"
SOURCES = {
    "station01.csv": (CN, "station01.csv",
        "047f7770ef8b07172590550fdaa729a9c9838a81fb2c2d439c8323a1c626a26c"),
    "station04.csv": (CN, "station04.csv",
        "5fd3a77d7fe7ef5cf75825b85c7a607f14dc29acdac0f5615f1cf0ad188c5af8"),
    "a.csv": (RO, "site_a/site_a_hourly_weather.csv",
        "295509cb2b0e332f81cbe63c7462f15eb29ffe84930b836df2e1a19d8537786d"),
    "b.csv": (RO, "site_b/site_b_hourly_weather.csv",
        "4cc144a101d6953895b66dcdf47f5058eab4952a6a6954840b10f041d3ddf4b1"),
    "met.csv": (RO, "archived_forecasts/site_a_and_b_lead1.csv",
        "9c18e860f78b351990bc69546eb417948acc125f91e007f24039c793f2add4a4"),
}

# Git object IDs allow retrieval of the same versions after a branch update.
BLOBS = {
    "station01.csv": "877b7e7b33f726f0e52598c6e0a7eeae94ebd689",
    "station04.csv": "341b2c1a8076aaab4e6390f98027299d91800cb6",
    "a.csv": "4c354a4720b8b760709ac9f6093c68464034450d",
    "b.csv": "e46f77866e520205b94dc520521a14f88bd2a1bf",
    "met.csv": "5eacd6fe9846cac5480c6179135b409d4175c3ee",
}


def verified(raw, sha, label):
    actual = hashlib.sha256(raw).hexdigest()
    if actual != sha:
        raise ValueError(f"Unexpected version for {label}. Got {actual}, expected {sha}")
    return raw


def download(url, limit, github=False):
    request = urllib.request.Request(url)
    if github:
        request.add_header("Accept", "application/vnd.github.raw+json")
    with urllib.request.urlopen(request, timeout=180) as response:
        data = response.read(limit+1)
    if len(data) > limit:
        raise ValueError(f"File larger than expected at {url}")
    return data


def prepare_au(path, archive=None):
    if not path.exists():
        raw = Path(archive).read_bytes() if archive else download(ARCHIVE, 1024**3)
        verified(raw, ARCHIVE_SHA, ARCHIVE)
        with zipfile.ZipFile(io.BytesIO(raw)) as outer:
            inner = outer.read("GEFCom2014 Data/GEFCom2014-S_V2.zip")
        with zipfile.ZipFile(io.BytesIO(inner)) as solar:
            def read(name):
                with solar.open("Solar/" + name) as stream:
                    return pd.read_csv(stream, float_precision="round_trip")
            # A rounded copy of the target occurs among predictors. Exclude it.
            forecast = read("Task 15/predictors15.csv").drop(columns="POWER")
            power = pd.concat([read("Task 15/train15.csv"), read("Solution to Task 15/Solution to Task 15.csv")])
        f = power.merge(forecast, on=["ZONEID", "TIMESTAMP"], how="outer", validate="one_to_one")
        f.rename(columns={"ZONEID": "site", "TIMESTAMP": "timestamp", "POWER": "power"}, inplace=True)
        f["timestamp"] = pd.to_datetime(f["timestamp"], format="%Y%m%d %H:%M")
        f = f.sort_values(["site", "timestamp"], ignore_index=True)
        check_au(f)
        # Preserve the original CSV record terminators on every platform.
        buf = io.BytesIO()
        with gzip.GzipFile(filename="solar.csv", fileobj=buf, mode="wb", mtime=0, compresslevel=5) as out:
            f.to_csv(out, index=False, lineterminator="\r\n")
        with path.open("xb") as out:
            out.write(buf.getvalue())
    check_au(pd.read_csv(path, parse_dates=["timestamp"]))
    print("Checked", path)


def check_au(f):
    time = pd.date_range("2012-04-01 01:00", "2014-07-01 00:00", freq="h")
    if (f.shape != (59112, 15) or f.isna().any().any() or set(f.site.unique()) != {1, 2, 3}
            or any(not pd.DatetimeIndex(rows.timestamp).equals(time) for _, rows in f.groupby("site"))):
        raise ValueError("Unexpected GEFCom2014-S structure or date range")


def prepare_csv(folder, name):
    path = folder / name
    repo, source, sha = SOURCES[name]
    if path.exists():
        verified(path.read_bytes(), sha, path)
    else:
        urls = [f"https://api.github.com/repos/{repo}/git/blobs/{BLOBS[name]}",
                f"https://raw.githubusercontent.com/{repo}/main/{source}",
                f"https://api.github.com/repos/{repo}/contents/{source}?ref=main"]
        for url in urls:
            try:
                raw = verified(download(url, 8_000_000, github=True), sha, url)
                break
            except (OSError, ValueError) as error:
                print(error)
        else:
            raise RuntimeError(f"Obtain {repo}/{source} and save it as {path} with SHA-256 {sha}")
        with path.open("xb") as out:
            out.write(raw)
    print("Checked", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--australia-zip", type=Path, help="GEFCom2014 competition archive")
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data")
    parser.add_argument("--regions", nargs="+", choices=("AU", "CN", "RO"), default=["AU", "CN", "RO"])
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    for region in args.regions:
        if region == "AU":
            prepare_au(args.data_dir/"solar.csv.gz", args.australia_zip)
        else:
            folder = args.data_dir/"pv_real"
            folder.mkdir(exist_ok=True)
            for filename, (owner, _, _) in SOURCES.items():
                if owner == (CN if region == "CN" else RO):
                    prepare_csv(folder, filename)
