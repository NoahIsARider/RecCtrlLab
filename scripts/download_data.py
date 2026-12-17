"""Dataset download helper.

The releases move and are re-packaged; every URL below is the canonical landing
page, not a hard-coded CDN link, so put the archive you actually downloaded in
`data/` and this script will put it where the adapters expect it.

    python scripts/download_data.py kuairand_1k --archive ~/Downloads/KuaiRand-1K.zip
    python scripts/download_data.py movielens --archive ~/Downloads/ml-25m.zip
    python scripts/download_data.py mind_small --archive ~/Downloads/MINDsmall_train.zip
    python scripts/download_data.py qilin --archive ~/Downloads/qilin.zip
    python scripts/download_data.py synthetic          # nothing to fetch

Without `--archive` the script only prints the landing page and what it expects
to find after extraction. It never guesses a checksum: pass `--md5` with the
value published on the dataset page if you want verification.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

LANDING = {
    "kuairand_1k": "https://zenodo.org/records/10439420 (KuaiRand-1K)",
    "movielens": "https://grouplens.org/datasets/movielens/25m/",
    "mind_small": "https://msnews.github.io/ (MIND small train)",
    "qilin": "the Qilin release page linked from its paper (SIGIR 2025)",
}

EXPECT = {
    "kuairand_1k": [
        "log_standard_*.csv",
        "log_random_*.csv",
        "video_features_basic_1k.csv",
        "user_features_1k.csv",
    ],
    "movielens": ["ratings.csv", "movies.csv"],
    "mind_small": ["behaviors.tsv", "news.tsv"],
    "qilin": ["*.csv or *.parquet with user_id / item_id columns"],
}


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
    else:
        raise SystemExit(f"unsupported archive type: {archive.suffix}; unzip it manually into {target}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["kuairand_1k", "movielens", "mind_small", "qilin", "synthetic"])
    ap.add_argument("--archive", type=Path, help="locally downloaded archive")
    ap.add_argument("--md5", help="expected md5, from the dataset page")
    args = ap.parse_args(argv)

    if args.name == "synthetic":
        print("synthetic needs no download; `python -m experiments.reproduce` generates it in memory.")
        return 0

    target = DATA / ("ml-25m" if args.name == "movielens" else args.name)
    if target.exists() and any(target.iterdir()) and not args.archive:
        print(f"{target} already populated")
        for pattern in EXPECT[args.name]:
            print(f"  expect: {pattern}")
        return 0

    if not args.archive:
        print(f"landing page: {LANDING[args.name]}")
        print(f"extract into: {target}")
        print("expected contents:")
        for pattern in EXPECT[args.name]:
            print(f"  {pattern}")
        return 0

    if not args.archive.exists():
        raise SystemExit(f"{args.archive} does not exist")
    digest = md5_of(args.archive)
    print(f"md5: {digest}")
    if args.md5 and args.md5.lower() != digest:
        raise SystemExit(f"md5 mismatch: expected {args.md5}, got {digest}")

    extract(args.archive, target)
    print(f"archive is still at {args.archive}; nothing is deleted automatically")
    print(f"extracted into {target}")
    for pattern in EXPECT[args.name]:
        print(f"  expect: {pattern}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
