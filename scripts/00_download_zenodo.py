#!/usr/bin/env python3
"""Download the LPBF defect dataset from Zenodo (record 14996806).

Downloads all archive files listed in the Zenodo record, verifies MD5
checksums against the record metadata, and extracts each archive into
data/raw/<archive_stem>/. Safe to re-run: verified files are skipped,
extraction is skipped when a completion marker exists.

Dataset: Yin, Akmal, Salmi, Bjorkstrand (2025). Annotated Image Dataset
for defects detection in Laser Powder Bed Fusion. Zenodo.
DOI: 10.5281/zenodo.14996806 (CC BY 4.0)
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import requests

RECORD_ID = "14996806"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
ZIP_DIR = RAW_DIR / "zips"
CHUNK = 1 << 20  # 1 MiB


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_record() -> dict:
    print(f"Fetching Zenodo record {RECORD_ID} ...")
    resp = requests.get(API_URL, timeout=60)
    resp.raise_for_status()
    record = resp.json()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAW_DIR / "zenodo_record.json", "w", newline="\n") as f:
        json.dump(record, f, indent=2)
    return record


def download_file(url: str, dest: Path, expected_md5: str, size: int) -> None:
    if dest.exists() and md5sum(dest) == expected_md5:
        print(f"  [skip] {dest.name} already present, checksum OK")
        return
    print(f"  [get ] {dest.name} ({size / 1e6:.1f} MB)")
    done = 0
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=CHUNK):
                f.write(chunk)
                done += len(chunk)
                if done % (200 * CHUNK) < CHUNK:
                    print(f"         {done / 1e6:7.0f} / {size / 1e6:.0f} MB")
    actual = md5sum(dest)
    if actual != expected_md5:
        raise RuntimeError(
            f"Checksum mismatch for {dest.name}: got {actual}, expected {expected_md5}"
        )
    print(f"  [ok  ] {dest.name} checksum verified")


def extract_zip(zip_path: Path) -> Path:
    out_dir = RAW_DIR / zip_path.stem
    marker = out_dir / ".extracted"
    if marker.exists():
        print(f"  [skip] {zip_path.stem} already extracted")
        return out_dir
    print(f"  [unzip] {zip_path.name} -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    marker.touch()
    return out_dir


def main() -> int:
    record = fetch_record()
    md = record["metadata"]
    print(f"Title   : {md['title']}")
    print(f"DOI     : {record.get('doi')}")
    print(f"Date    : {md.get('publication_date')}")
    print(f"License : {md.get('license', {}).get('id')}")

    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    for finfo in record["files"]:
        name = finfo["key"]
        url = finfo["links"]["self"]
        expected = finfo["checksum"].split(":", 1)[1]
        download_file(url, ZIP_DIR / name, expected, finfo["size"])

    print("Extracting archives ...")
    for finfo in record["files"]:
        extract_zip(ZIP_DIR / finfo["key"])

    print("Done. Raw data in", RAW_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
