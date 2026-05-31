"""
Process KYC submission spreadsheet and extract addresses using Llama 3.2-11B Vision.

Usage:
    python process_submissions.py submissions.xlsx
    python process_submissions.py submissions.xlsx --output results.json
    python process_submissions.py submissions.xlsx --no-4bit       # full precision, A100 only
    python process_submissions.py submissions.xlsx --skip-vlm      # metadata only, no image processing
"""

import sys
import json
import re
import argparse
import tempfile
from pathlib import Path
from datetime import datetime

import requests
import pandas as pd

# Column names as they appear in the xlsx
COL_TIMESTAMP   = "Timestamp"
COL_EMAIL       = "Email Address"
COL_NAME        = "Name"
COL_PHONE       = "Registered Phone number"
COL_AREA        = "Area"
COL_METER_NO    = "Meter Number"
COL_METER_PHOTO = "Meter photo"
COL_PERSONAL_KYC = "Personal KYC (Except AADHAR)"
COL_ADDRESS_KYC  = "Address KYC (Except AADHAR)"


# ── Google Drive helpers ───────────────────────────────────────────────────────

def _extract_drive_id(url: str) -> str | None:
    """Extract file ID from any Google Drive URL format."""
    if not isinstance(url, str) or not url.strip():
        return None
    patterns = [
        r"id=([a-zA-Z0-9_-]{20,})",
        r"/file/d/([a-zA-Z0-9_-]{20,})",
        r"/open\?id=([a-zA-Z0-9_-]{20,})",
    ]
    for pattern in patterns:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None


def download_drive_image(url: str, dest: Path) -> bool:
    """Download a Google Drive shared file to dest. Returns True on success."""
    file_id = _extract_drive_id(url)
    if not file_id:
        return False

    session = requests.Session()
    dl_url = f"https://drive.google.com/uc?export=download&id={file_id}"

    resp = session.get(dl_url, stream=True, timeout=30)

    # Large files get a virus-scan warning page — grab the confirmation token
    if "text/html" in resp.headers.get("Content-Type", ""):
        token_match = re.search(r'confirm=([0-9A-Za-z_-]+)', resp.text)
        if token_match:
            dl_url = f"{dl_url}&confirm={token_match.group(1)}"
            resp = session.get(dl_url, stream=True, timeout=30)

    if resp.status_code != 200:
        return False

    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=32768):
            if chunk:
                f.write(chunk)
    return True


# ── VLM helpers ───────────────────────────────────────────────────────────────

def load_vlm(model_id: str, load_in_4bit: bool):
    sys.path.insert(0, str(Path(__file__).parent))
    from vlm.extract import load_model
    return load_model(model_id, load_in_4bit=load_in_4bit)


def run_extraction(model, processor, image_path: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).parent))
    from vlm.extract import extract_from_image
    return extract_from_image(model, processor, str(image_path))


# ── Row processing ─────────────────────────────────────────────────────────────

def process_row(row: pd.Series, model, processor, tmp_dir: Path, skip_vlm: bool) -> dict:
    record = {
        "timestamp":    str(row.get(COL_TIMESTAMP, "")),
        "email":        str(row.get(COL_EMAIL, "")),
        "name":         str(row.get(COL_NAME, "")),
        "phone":        str(row.get(COL_PHONE, "")),
        "area":         str(row.get(COL_AREA, "")),
        "meter_number": str(row.get(COL_METER_NO, "")),
        "personal_kyc": _process_image_column(
            row.get(COL_PERSONAL_KYC), "personal_kyc",
            model, processor, tmp_dir, skip_vlm
        ),
        "address_kyc": _process_image_column(
            row.get(COL_ADDRESS_KYC), "address_kyc",
            model, processor, tmp_dir, skip_vlm
        ),
    }
    return record


def _process_image_column(
    url, label: str, model, processor, tmp_dir: Path, skip_vlm: bool
) -> dict:
    result = {"source_url": str(url) if pd.notna(url) else None, "extraction": None}

    if not isinstance(url, str) or not url.strip() or pd.isna(url):
        result["error"] = "no_url"
        return result

    dest = tmp_dir / f"{label}_{_extract_drive_id(url) or 'file'}.jpg"

    print(f"  Downloading {label}: {url[:60]}...")
    if not download_drive_image(url, dest):
        result["error"] = "download_failed"
        return result

    if skip_vlm:
        result["extraction"] = None
        return result

    print(f"  Extracting from {label}...")
    try:
        result["extraction"] = run_extraction(model, processor, dest)
    except Exception as e:
        result["extraction"] = None
        result["error"] = f"extraction_failed: {e}"

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Process KYC submission xlsx and extract addresses with Llama 3.2-11B Vision"
    )
    parser.add_argument("xlsx", help="Path to the xlsx submissions file")
    parser.add_argument("--output", help="Output JSON file path (default: <xlsx_name>_results.json)")
    parser.add_argument(
        "--model", default="unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit",
        help="HuggingFace model ID"
    )
    parser.add_argument("--no-4bit", action="store_true", help="Load in BF16 (needs ~22 GB VRAM)")
    parser.add_argument("--skip-vlm", action="store_true", help="Download images but skip VLM extraction")
    args = parser.parse_args()

    xlsx_path = Path(args.xlsx)
    if not xlsx_path.exists():
        sys.exit(f"File not found: {xlsx_path}")

    output_path = Path(args.output) if args.output else xlsx_path.with_suffix("").with_name(
        xlsx_path.stem + "_results.json"
    )

    print(f"Reading: {xlsx_path}")
    df = pd.read_excel(xlsx_path, dtype=str)
    df = df.where(pd.notna(df), None)
    print(f"  {len(df)} rows found")

    model, processor = (None, None)
    if not args.skip_vlm:
        print(f"Loading model: {args.model} ...")
        model, processor = load_vlm(args.model, load_in_4bit=not args.no_4bit)
        print("  Model ready.")

    records = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, row in df.iterrows():
            print(f"\nRow {idx + 1}/{len(df)} — {row.get(COL_NAME, '?')} / {row.get(COL_EMAIL, '?')}")
            record = process_row(row, model, processor, Path(tmp_dir), skip_vlm=args.skip_vlm)
            records.append(record)

    output = {
        "processed_at": datetime.utcnow().isoformat() + "Z",
        "source_file": str(xlsx_path),
        "total_records": len(records),
        "records": records,
    }

    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone. Results written to: {output_path}")


if __name__ == "__main__":
    main()
