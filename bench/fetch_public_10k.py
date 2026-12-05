#!/usr/bin/env python3
"""
kv-tiering-lab: Public SEC Form 10-K Annual Report Fetcher (Pure Stdlib)

Downloads publicly disclosed NVIDIA Corporation Form 10-K filings directly
from SEC EDGAR, strips HTML/iXBRL tags, normalizes whitespace, and writes
a clean UTF-8 plain-text corpus file for reproducible `bench/loadgen.py` runs.

SEC EDGAR Fair Access Policy requires a descriptive User-Agent header with
contact info (otherwise SEC returns HTTP 403).

Usage:
  python3 bench/fetch_public_10k.py \
      --output ~/datasets/nvda_10k_public.txt \
      --user-agent "kv-tiering-lab yourname@example.com"
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html.parser
import pathlib
import re
import sys
import time
import urllib.request
from typing import List, Tuple


# Verified public SEC EDGAR Form 10-K URLs (NVIDIA Corp, CIK 0001045810)
DEFAULT_FILINGS: List[Tuple[str, str]] = [
    (
        "NVIDIA FY2025 Form 10-K (period ended 2025-01-26)",
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm",
    ),
    (
        "NVIDIA FY2024 Form 10-K (period ended 2024-01-28)",
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581024000029/nvda-20240128.htm",
    ),
]


class _SEC10KTextExtractor(html.parser.HTMLParser):
    """Strip HTML and inline-XBRL hidden metadata blocks cleanly."""

    SKIP_TAGS = {"script", "style", "head", "ix:header", "ix:hidden"}
    BLOCK_TAGS = {"p", "div", "tr", "li", "h1", "h2", "h3", "h4", "br", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and t in self.BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth == 0 and t in self.BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._chunks.append(data)

    def get_clean_text(self) -> str:
        raw = "".join(self._chunks)
        # Normalize non-breaking spaces and collapse excessive blank lines
        raw = raw.replace("\xa0", " ").replace("\u200b", "")
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        # Drop pure numeric/short separator noise lines while preserving real prose
        kept = [ln for ln in lines if len(ln) >= 25]
        return "\n\n".join(kept)


def fetch_url(url: str, user_agent: str, timeout: float = 60.0) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return raw.decode("utf-8", errors="ignore")


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch clean plain-text public SEC 10-K annual reports.")
    p.add_argument("--output", required=True, help="Destination .txt path (outside Git repo, e.g. ~/datasets/nvda_10k.txt)")
    p.add_argument(
        "--user-agent",
        required=True,
        help='SEC-compliant User-Agent header, e.g. "kv-tiering-lab yourname@example.com"',
    )
    p.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout per filing in seconds")
    args = p.parse_args()

    out_path = pathlib.Path(args.output).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sections: List[str] = []
    for idx, (label, url) in enumerate(DEFAULT_FILINGS):
        print(f"[fetch] ({idx + 1}/{len(DEFAULT_FILINGS)}) Downloading {label} ...")
        html_doc = fetch_url(url, user_agent=args.user_agent, timeout=args.timeout)
        extractor = _SEC10KTextExtractor()
        extractor.feed(html_doc)
        clean = extractor.get_clean_text()
        print(f"[fetch]   extracted {len(clean):,} chars (~{len(clean) / 3.8:,.0f} est. English tokens)")
        sections.append(f"=== {label} ===\n\n{clean}")
        if idx + 1 < len(DEFAULT_FILINGS):
            time.sleep(0.5)  # Respect SEC fair-access rate limit

    combined = "\n\n".join(sections) + "\n"
    out_path.write_text(combined, encoding="utf-8")
    digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]
    print(f"[fetch] Done -> {out_path} ({len(combined) / 1024:.1f} KiB, sha256={digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
