"""Download freely licensed example images from Wikimedia Commons.

Helper for COSC-4117EL Assignment 3 (Group 6); not part of the submission.
Written with Claude (Anthropic) and run by the group.

Every downloaded file comes from Wikimedia Commons, whose files are released
under free licences (CC BY, CC BY-SA, CC0, public domain, ...). The author,
licence and source page of each image are written to attribution.csv in the
output folder, so the images can be credited in the report.

Usage (in the project folder, with the virtual environment active):
    python fetch_commons_images.py
    python fetch_commons_images.py --query "Coca-Cola bottle" --num 40 --out raw/web_soda

The images are NOT added to dataset/ automatically: look through the output
folder first, delete anything that is not a clear photo of a single bottle
(logos, vending machines, adverts, people), and only then copy the rest.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
# Wikimedia asks every script to identify itself with a descriptive User-Agent.
USER_AGENT = "COSC4117-A3-G6-coursework/1.0 (Laurentian University student project; image download for a class model)"
ALLOWED_MIME = {"image/jpeg", "image/png"}


def api_get(params: dict) -> dict:
    """Call the Commons API and return the decoded JSON."""
    url = API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def strip_html(text: str) -> str:
    """Author names in the metadata often contain HTML links; keep the text only."""
    return re.sub(r"<[^>]+>", "", text or "").strip()


def search_images(query: str):
    """Yield (title, image info) for file pages matching the query, page by page."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,          # 6 = File: pages
        "gsrlimit": 50,
        "prop": "imageinfo",
        "iiprop": "url|mime|extmetadata",
        "iiurlwidth": 640,          # ask Commons for a 640-px-wide copy, enough for 224x224 training
    }
    while True:
        data = api_get(params)
        pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
        for page in pages:
            info = (page.get("imageinfo") or [None])[0]
            if info:
                yield page["title"], info
        if "continue" not in data:
            return
        params.update(data["continue"])


def download(url: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())


def main() -> None:
    parser = argparse.ArgumentParser(description="Download freely licensed images from Wikimedia Commons.")
    parser.add_argument("--query", default="Coca-Cola bottle", help="Search words.")
    parser.add_argument("--num", type=int, default=40, help="How many images to download.")
    parser.add_argument("--out", default="raw/web_soda", help="Output folder.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, count = [], 0
    print(f"Searching Wikimedia Commons for: {args.query}")

    for title, info in search_images(args.query):
        if count >= args.num:
            break
        if info.get("mime") not in ALLOWED_MIME:
            continue
        meta = info.get("extmetadata", {})
        licence = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
        if not licence:          # skip anything whose licence is not stated
            continue
        url = info.get("thumburl") or info.get("url")
        suffix = ".png" if info["mime"] == "image/png" else ".jpg"
        file_name = f"commons_{count:03d}{suffix}"
        try:
            download(url, out_dir / file_name)
        except Exception as error:  # one failed file should not stop the rest
            print(f"  skipped {title}: {error}")
            continue
        rows.append({
            "file": file_name,
            "title": title,
            "author": strip_html(meta.get("Artist", {}).get("value", "")),
            "licence": licence,
            "source": info.get("descriptionurl", ""),
        })
        count += 1
        print(f"  {count:3d}/{args.num}  {file_name}  ({licence})  {title}")
        time.sleep(0.5)  # be polite to the Wikimedia servers

    with (out_dir / "attribution.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "title", "author", "licence", "source"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Done: {count} images in {out_dir}/, credits in {out_dir}/attribution.csv")
    print("Next: open the folder, delete images that are not clear single-bottle photos.")


if __name__ == "__main__":
    main()
