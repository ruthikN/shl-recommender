"""
build_catalog.py  –  Run this FIRST before starting the server.

Downloads the real SHL catalog from their endpoint and converts it
to the format our agent uses.

Usage:
    python build_catalog.py

Output: catalog.json
"""

import json
import re
import sys
import urllib.request

CATALOG_URL = "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"

# Map SHL "keys" strings → single-letter test type codes
KEYS_TO_CODE = {
    "Ability & Aptitude":          "A",
    "Personality & Behavior":      "P",
    "Knowledge & Skills":          "K",
    "Simulations":                 "S",
    "Biodata & Situational Judgment": "B",
    "Competencies":                "C",
    "Development & 360":           "D",
    "Assessment Exercises":        "E",
}


def keys_to_test_type(keys: list[str]) -> str:
    """Convert SHL keys array to comma-separated type codes like 'K,S' or 'P'."""
    codes = []
    for k in keys:
        code = KEYS_TO_CODE.get(k)
        if code and code not in codes:
            codes.append(code)
    return ",".join(codes) if codes else "K"


def convert_item(raw: dict) -> dict:
    """Convert one raw catalog item to our internal format."""
    return {
        "name":        raw.get("name", "").strip(),
        "url":         raw.get("link", "").strip(),
        "test_type":   keys_to_test_type(raw.get("keys", [])),
        "description": (raw.get("description") or "").strip()[:500],
        "job_levels":  raw.get("job_levels", []),
        "languages":   raw.get("languages", []),
        "duration":    raw.get("duration", ""),
        "remote":      raw.get("remote", ""),
        "adaptive":    raw.get("adaptive", ""),
        "keys":        raw.get("keys", []),   # keep originals for context
    }


def main():
    print(f"Downloading catalog from:\n  {CATALOG_URL}\n")
    try:
        req = urllib.request.Request(
            CATALOG_URL,
            headers={"User-Agent": "Mozilla/5.0 SHL-Assignment-Bot/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_data = json.load(resp)
    except Exception as exc:
        print(f"ERROR downloading catalog: {exc}")
        sys.exit(1)

    print(f"Downloaded {len(raw_data)} raw items.")

    # Convert and deduplicate by URL
    seen_urls: set[str] = set()
    catalog = []
    for raw in raw_data:
        item = convert_item(raw)
        if not item["name"] or not item["url"]:
            continue
        if item["url"] in seen_urls:
            continue
        seen_urls.add(item["url"])
        catalog.append(item)

    # Stats
    from collections import Counter
    type_dist = Counter()
    for item in catalog:
        for code in item["test_type"].split(","):
            type_dist[code] += 1

    print(f"Unique assessments after dedup: {len(catalog)}")
    print(f"Type distribution: {dict(type_dist)}")

    with open("catalog.json", "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to catalog.json")
    print("Run: uvicorn main:app --reload")


if __name__ == "__main__":
    main()
