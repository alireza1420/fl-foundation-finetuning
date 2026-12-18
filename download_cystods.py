"""Download only the published annotated malignant white-light subset from OSF."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import re
import time
from urllib.request import urlopen
from urllib.error import HTTPError

DATA = Path(__file__).resolve().parent / "data"
METADATA_SHA256 = "789eb367917a64e2f5ee163b83fce81041edb3b22f8659897b8e7ac6ca0ce6b5"
FOLDERS = {
    "images": "6883c4851f60df395a84faee",
    "segmentations": "688413af2a29f9bd26e7cc33",
}


def fetch(url):
    for attempt in range(6):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 5:
                raise
            header = exc.headers.get("Retry-After", "")
            delay = max(60, int(header) if header.isdigit() else 60 * (attempt + 1))
            print(f"OSF HTTP {exc.code}; waiting {delay}s before retrying.", flush=True)
            time.sleep(delay)
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def download(entry):
    folder, item = entry
    name = item["attributes"]["name"]
    target = DATA / folder / name
    expected = item["attributes"]["extra"]["hashes"]["sha256"]
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return
    content = fetch(item["links"]["download"])
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {name}")
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.write_bytes(content)
    temporary.replace(target)


if __name__ == "__main__":
    metadata = DATA / "cystods.csv"
    if hashlib.sha256(metadata.read_bytes()).hexdigest() != METADATA_SHA256:
        raise ValueError("This is not the pinned OSF version of cystods.csv.")
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        images = {r["filename"] + ".png" for r in csv.DictReader(stream)
                  if r["class"] == "Malignant" and r["json"] == "1"
                  and r["modality"] == "WLC"}
    if not images or any(not re.fullmatch(r"[a-zA-Z0-9]{8}\.png", n) for n in images):
        raise ValueError("Unexpected image names or empty cohort.")
    print(f"Eligible CystoDS images: {len(images)}", flush=True)
    jobs = []
    index_path = DATA / "osf_subset_index.json"
    if index_path.exists():
        jobs = json.loads(index_path.read_text())
    for folder, identifier in ({} if jobs else FOLDERS).items():
        (DATA / folder).mkdir(exist_ok=True)
        suffix = ".png" if folder == "images" else ".json"
        missing = {Path(n).with_suffix(suffix).name for n in images}
        url = f"https://api.osf.io/v2/nodes/xvdhy/files/osfstorage/{identifier}/?page[size]=100"
        page_number = 0
        while url and missing:
            page = json.loads(fetch(url))
            for item in page["data"]:
                name = item["attributes"]["name"]
                if name in missing:
                    jobs.append((folder, item))
                    missing.remove(name)
            url = page["links"]["next"]
            page_number += 1
            if page_number % 10 == 0:
                print(f"{folder}: indexed {page_number} pages; {len(missing)} still unmatched", flush=True)
        if missing:
            raise RuntimeError(f"OSF index missing {len(missing)} files in {folder}.")
    if not index_path.exists():
        index_path.write_text(json.dumps(jobs, indent=2))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, _ in enumerate(pool.map(download, jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                print(f"Verified files: {i}/{len(jobs)}", flush=True)
    provenance = [
        {"folder": folder, "name": item["attributes"]["name"],
         "sha256": item["attributes"]["extra"]["hashes"]["sha256"]}
        for folder, item in jobs
    ]
    pending = DATA / "verified_files.pending"
    pending.write_text(json.dumps(provenance, indent=2))
    pending.replace(DATA / "verified_files.json")

