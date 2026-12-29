"""Fetch curated open-license online courses & engineering standards into data/raw/.

Supports NASA public-domain handbooks/standards, MIT xv6-riscv kernel source,
and IETF RFC specifications. Records SHA-256 hashes, byte sizes, and licenses
in `data/raw/manifest.json` for strict scientific provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

DEFAULT_SOURCES = Path(__file__).resolve().parent / "sources.json"


def _extract_pdf_text(pdf_path: Path, out_txt: Path) -> bool:
    """Extract plain text from a downloaded PDF if pypdf is installed."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return False
    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    out_txt.write_text("\n\n".join(pages), encoding="utf-8", errors="ignore")
    return True


def fetch_sources(
    sources_path: Path,
    out_dir: Path,
    selected_ids: set[str] | None = None,
    include_pdfs: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> dict:
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"items": []}
    by_id = {item["id"]: item for item in existing.get("items", [])}

    downloaded = 0
    skipped = 0
    failed = 0

    for src in sources:
        sid = src["id"]
        if selected_ids and sid not in selected_ids:
            continue
        if src["kind"] == "pdf" and not include_pdfs and not selected_ids:
            skipped += 1
            continue
        target = out_dir / src["filename"]
        if not force and target.is_file() and target.stat().st_size > 0 and sid in by_id:
            skipped += 1
            print(f"[SKIP] {sid}: already downloaded ({target.stat().st_size:,} bytes)")
            continue
        if dry_run:
            print(f"[DRY] {sid} ({src['license']}) -> {src['url']}")
            continue
        try:
            req = urllib.request.Request(src["url"], headers={"User-Agent": "SysHackAI-Research-Fetcher/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            target.write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            extracted_txt = None
            if src["kind"] == "pdf":
                txt_path = target.with_suffix(".txt")
                if _extract_pdf_text(target, txt_path):
                    extracted_txt = txt_path.name
            by_id[sid] = {
                "id": sid,
                "title": src["title"],
                "tier": src["tier"],
                "kind": src["kind"],
                "license": src["license"],
                "url": src["url"],
                "filename": src["filename"],
                "extracted_txt": extracted_txt,
                "bytes": len(data),
                "sha256": sha,
            }
            downloaded += 1
            extra = f" (+ extracted {extracted_txt})" if extracted_txt else (" (install pypdf to convert PDF->txt)" if src["kind"] == "pdf" else "")
            print(f"[OK] {sid}: {len(data):,} bytes{extra}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {sid}: {exc}")

    if not dry_run:
        manifest_path.write_text(json.dumps({"items": list(by_id.values())}, indent=2), encoding="utf-8")
    return {"downloaded": downloaded, "skipped": skipped, "failed": failed, "manifest": str(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download curated open systems engineering courses & standards.")
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES))
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--ids", nargs="*", help="Optional subset of source IDs to download")
    parser.add_argument("--include-pdfs", action="store_true", help="Also download NASA/JPL & Systems textbook PDFs")
    parser.add_argument("--force", action="store_true", help="Re-download files even if already present")
    parser.add_argument("--list", action="store_true", help="List available sources and exit")
    args = parser.parse_args()

    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    if args.list:
        for s in sources:
            print(f"  {s['id']:22s} | T{s['tier']} | {s['kind']:4s} | {s['title']} ({s['license']})")
        return

    res = fetch_sources(
        Path(args.sources),
        Path(args.out_dir),
        selected_ids=set(args.ids) if args.ids else None,
        include_pdfs=args.include_pdfs,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
