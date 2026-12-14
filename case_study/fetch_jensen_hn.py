"""
Fetch timestamped English Hacker News posts and comments mentioning Jensen Huang
from Nov 5, 2026 to Dec 5, 2026 via the official public Algolia HN Search API.

Paginates day-by-day to avoid Algolia's 1,000-hit per-query cap and saves
`jensen_huang_hn_nov_dec_2026.csv` inside `case_study/`.
"""

import datetime as dt
import html
import re
import time
from pathlib import Path

import pandas as pd
import requests

CASE_DIR = Path(__file__).resolve().parent
OUT_CSV = CASE_DIR / "jensen_huang_hn_nov_dec_2026.csv"
TAG_RE = re.compile(r"<[^>]+>")


def clean_hn_html(raw: str) -> str:
    if not raw:
        return ""
    s = raw.replace("<p>", "\n").replace("<br>", "\n").replace("<br/>", "\n")
    s = TAG_RE.sub("", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def fetch_day(day_start: dt.datetime, day_end: dt.datetime):
    ts0 = int(day_start.timestamp())
    ts1 = int(day_end.timestamp())
    records = []
    page = 0
    while True:
        params = {
            "query": '"Jensen Huang"',
            "numericFilters": f"created_at_i>={ts0},created_at_i<{ts1}",
            "hitsPerPage": 200,
            "page": page,
        }
        r = requests.get("https://hn.algolia.com/api/v1/search_by_date", params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
        hits = data.get("hits", [])
        if not hits:
            break
        for h in hits:
            tags = h.get("_tags", [])
            item_type = "story" if "story" in tags else ("comment" if "comment" in tags else "other")
            if item_type == "story":
                text = (h.get("title") or "").strip()
                story_text = clean_hn_html(h.get("story_text") or "")
                if story_text:
                    text = f"{text}\n{story_text}"
            else:
                text = clean_hn_html(h.get("comment_text") or "")
            if not text or len(text) < 12:
                continue
            story_title = (h.get("story_title") or h.get("title") or "").strip()
            if "jensen" not in text.lower() and "jensen" not in story_title.lower():
                continue
            records.append(
                {
                    "id": str(h.get("objectID", "")),
                    "created_at": h.get("created_at", ""),
                    "date": h.get("created_at", "")[:10],
                    "type": item_type,
                    "author": h.get("author", ""),
                    "story_title": story_title,
                    "text": text,
                }
            )
        page += 1
        if page >= data.get("nbPages", 0):
            break
        time.sleep(0.1)
    return records


def main():
    start_date = dt.datetime(2026, 11, 5, 0, 0, 0, tzinfo=dt.timezone.utc)
    end_date = dt.datetime(2026, 12, 6, 0, 0, 0, tzinfo=dt.timezone.utc)

    all_rows = []
    cur = start_date
    while cur < end_date:
        nxt = cur + dt.timedelta(days=1)
        day_rows = fetch_day(cur, nxt)
        print(f"  {cur.strftime('%Y-%m-%d')}: {len(day_rows):4d} items")
        all_rows.extend(day_rows)
        cur = nxt
        time.sleep(0.12)

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["id"]).sort_values("created_at").reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df):,} unique English HN items to {OUT_CSV}")


if __name__ == "__main__":
    main()
