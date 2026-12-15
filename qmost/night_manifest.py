"""Build a per-night manifest (science + that morning's calibrations) and download its raw files."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent


def when(dp_id):
    return datetime.fromisoformat(dp_id.removeprefix("QMOST."))


def pick(science, path, cals):
    """The first complete calibration sequence after the science, and the nearest earlier twilight set."""
    t0 = min(when(s["dp_id"]) for s in science)
    mine = [r for r in cals if f"_{path}_" in r["origfile"]]
    morning = [r for r in mine if t0 < when(r["dp_id"]) < t0 + timedelta(hours=20)]
    out = [("science", s) for s in science]
    for role, kind, n in (("bias", "BIAS", 3), ("arc", "WAVE,DAY,SIMUARC", 2), ("simufp", "WAVE,DAY,SIMUFPE", 1),
                          ("facilityfp", "WAVE,DAY", 1), ("day", "FLAT,DAY", 3)):
        chosen = [r for r in morning if r["dp_type"] == kind][:n]
        if len(chosen) < n:
            raise ValueError(f"missing {kind} after {t0}")
        out += [(role, r) for r in chosen]
    sky = sorted((r for r in mine if r["dp_type"] == "FLAT,SKY"), key=lambda r: abs(when(r["dp_id"]) - t0))
    night = sorted((r for r in sky if abs(when(r["dp_id"]) - when(sky[0]["dp_id"])) < timedelta(hours=1)),
                   key=lambda r: r["dp_id"])
    out += [("twilight", r) for r in night[-5::2]]
    return out


def url(row):
    return row.get("access_url") or f"https://dataportal.eso.org/dataPortal/file/{row['dp_id']}"


def fetch(row, raw):
    dst = raw / f"{row['dp_id']}.fits.fz"
    if dst.exists():
        return
    tmp = dst.with_suffix(".part")
    for attempt in range(4):
        try:
            with requests.get(url(row), stream=True, timeout=(20, 120)) as resp:
                resp.raise_for_status()
                chunks = resp.iter_content(chunk_size=1 << 20)
                first = next(chunks)
                if not first.startswith(b"SIMPLE  ="):
                    raise ValueError("not FITS")
                with tmp.open("wb") as f:
                    f.write(first)
                    for c in chunks:
                        f.write(c)
            if tmp.stat().st_size % 2880:
                raise ValueError(f"incomplete {tmp.stat().st_size}")
            tmp.rename(dst)
            print("got", dst.name, flush=True)
            return
        except (requests.RequestException, ValueError, StopIteration) as exc:
            print("retry", row["dp_id"], attempt, str(exc)[:120], flush=True)
    raise RuntimeError(row["dp_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=("CCDLRA", "CCDLRB"))
    parser.add_argument("out", type=Path)
    parser.add_argument("science", nargs="+", help="Science exposure start times as QMOST.<isot> of any detector.")
    parser.add_argument("--inventory", type=Path, default=HERE,
                        help="Directory with the ESO raw-archive listings qmost_science.csv and lr_cals.csv.")
    args = parser.parse_args()
    science_rows = list(csv.DictReader((args.inventory / "qmost_science.csv").open()))
    cals = list(csv.DictReader((args.inventory / "lr_cals.csv").open()))
    science = []
    for s in args.science:
        t = when(s)
        match = [r for r in science_rows if f"_{args.path}_" in r["origfile"]
                 and abs((when(r["dp_id"]) - t).total_seconds()) < 5]
        if len(match) != 1:
            raise ValueError(f"{s}: {len(match)} {args.path} science files")
        science.append(match[0])
    rows = pick(science, args.path, cals)
    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    with (args.out / "manifest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["role", "dp_id", "origfile", "dp_type", "access_url"])
        for role, r in rows:
            w.writerow([role, r["dp_id"], r["origfile"], r.get("dp_type", "OBJECT"), url(r)])
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda r: fetch(r[1], args.out / "raw"), rows))


if __name__ == "__main__":
    main()
