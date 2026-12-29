"""Download openly licensed (Creative Commons) photos of a dish from Openverse.

Openverse (openverse.org) indexes CC-licensed images from Wikimedia Commons,
Flickr and others. Every download is logged with title, creator, license and
source URL in <out>/attribution.csv so the dataset can be credited.

    python scripts/fetch_openverse.py nihari "nihari" "nalli nihari" --out data/custom_raw/nihari

Results still need a manual pass: searches also return restaurant signs,
sketches and other dishes. Review the folder and delete what isn't the dish.
"""
from __future__ import annotations

import argparse
import csv
import io
import time
import urllib.parse
import urllib.request
from pathlib import Path

import json
from PIL import Image

API = "https://api.openverse.org/v1/images/"
UA = {"User-Agent": "food-image-classification-course-project/1.0"}

try:  # python.org macOS builds lack root certs
    import certifi, ssl
    CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    CTX = None


def get(url: str, timeout=30) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read()


def search(query: str, max_pages: int = 2):
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode({"q": query, "page_size": 20, "page": page, "mature": "false"})
        try:
            data = json.loads(get(f"{API}?{params}"))
        except Exception as e:  # end of results or rate limit
            print(f"  [{query}] page {page}: {e}")
            break
        results = data.get("results", [])
        yield from results
        if page >= data.get("page_count", 0) or not results:
            break
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dish")
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=640)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "attribution.csv"
    seen = set()
    if log_path.exists():
        seen = {row["id"] for row in csv.DictReader(open(log_path))}
    new_file = not log_path.exists()
    log = open(log_path, "a", newline="")
    w = csv.DictWriter(log, fieldnames=["file", "id", "title", "creator", "license", "license_version", "source", "landing_url"])
    if new_file:
        w.writeheader()

    n = 0
    for q in a.queries:
        for r in search(q):
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            for url in (r.get("thumbnail"), r.get("url")):
                if not url:
                    continue
                try:
                    img = Image.open(io.BytesIO(get(url))).convert("RGB")
                except Exception:
                    continue
                if min(img.size) < 150:
                    continue
                img.thumbnail((a.max_side, a.max_side))
                fname = f"{a.dish}_{r['id'][:8]}.jpg"
                img.save(out / fname, quality=90)
                w.writerow({
                    "file": fname, "id": r["id"], "title": r.get("title"), "creator": r.get("creator"),
                    "license": r.get("license"), "license_version": r.get("license_version"),
                    "source": r.get("source"), "landing_url": r.get("foreign_landing_url"),
                })
                n += 1
                break
        print(f"  [{q}] total saved so far: {n}")
    log.close()
    print(f"{a.dish}: {n} new images in {out}")


if __name__ == "__main__":
    main()
