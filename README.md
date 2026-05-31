# VLM Address Extraction

Extracts structured address information from Indian identity document photographs using **Meta Llama 3.2-11B Vision Instruct**. The model reads the document image directly — no OCR step, no preprocessing pipeline.

**Supported documents:** Driving Licence, Voter ID, PAN Card, Electricity Bill  
**Supported languages:** English, Tamil (and other South Asian scripts)

---

## Files

| File | Description |
|---|---|
| `extract.py` | Main inference script — runs the model on an image or text |
| `process_submissions.py` | Batch processor — reads an xlsx file, downloads Google Drive images, runs extraction on each row |
| `download_model.py` | Legacy GGUF downloader — not used by `extract.py` |
| `requirements.txt` | Python dependencies |
| `models/` | Model weight cache (auto-populated on first run, gitignored) |

---

## Installation

```bash
pip install -r requirements.txt
```

For **NVIDIA GPU** (recommended), ensure your CUDA drivers are up to date. The default model (`unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit`) is pre-quantised to 4-bit and requires ~7 GB VRAM.

---

## Quick Start

```bash
# Extract address from an ID document image
python vlm/extract.py --image images/front_of_id.jpg
```

The model (~6 GB) downloads automatically on first run and is cached locally.

---

## extract.py

### Usage

```bash
# From image (recommended — model reads the photo directly)
python vlm/extract.py --image <path_to_image>

# From raw text (debug mode — skips vision, tests extraction only)
python vlm/extract.py --text "Name: John Doe\nAddress: 12 Anna Nagar, Chennai 600040"

# Use a different model
python vlm/extract.py --image <path> --model unsloth/Llama-3.2-11B-Vision-Instruct

# Full precision — requires ~22 GB VRAM (A100 / H100)
python vlm/extract.py --image <path> --no-4bit
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--image` | — | Path to the document image (JPG, PNG, WEBP) |
| `--text` | — | Raw OCR text string (alternative to `--image`) |
| `--model` | `unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit` | HuggingFace model ID or local path |
| `--no-4bit` | off | Load in BF16 instead of 4-bit quantisation |

One of `--image` or `--text` is required.

### Output

```json
{
  "id_type": "driving_license",
  "address": "NO 18 SAMPLE STREET EXAMPLE NAGAR COIMBATORE 641000",
  "confidence": 0.92,
  "warnings": []
}
```

| Field | Type | Description |
|---|---|---|
| `id_type` | string | `driving_license`, `voter_id`, `pan_card`, `electricity_bill`, or `unknown` |
| `address` | string / null | Full address as printed on the document |
| `confidence` | float 0–1 | How complete and clearly readable the address is |
| `warnings` | array | e.g. `blurry_image`, `partial_address`, `tamil_content` |

### Programmatic use (avoid reloading the model)

```python
from vlm.extract import load_model, extract_from_image, extract_from_text

# Load once
model, processor = load_model()

# Call as many times as needed — model stays in memory
result1 = extract_from_image(model, processor, "images/id1.jpg")
result2 = extract_from_image(model, processor, "images/id2.jpg")
```

---

## process_submissions.py

Batch processes a Google Form submission spreadsheet. Downloads KYC document images from Google Drive and runs `extract.py` on each.

### Expected xlsx columns

| Column | Description |
|---|---|
| `Timestamp` | Submission timestamp |
| `Email Address` | Respondent email |
| `Name` | Customer name |
| `Registered Phone number` | Customer phone |
| `Area` | Service area |
| `Meter Number` | Electricity meter number |
| `Meter photo` | Google Drive link to meter photograph |
| `Personal KYC (Except AADHAR)` | Google Drive link to personal ID document |
| `Address KYC (Except AADHAR)` | Google Drive link to address proof document |

### Usage

```bash
# Basic
python vlm/process_submissions.py submissions.xlsx

# Custom output path
python vlm/process_submissions.py submissions.xlsx --output results/june_batch.json

# Download images only, skip VLM (useful for testing Drive access)
python vlm/process_submissions.py submissions.xlsx --skip-vlm

# Full precision model
python vlm/process_submissions.py submissions.xlsx --no-4bit
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `xlsx` | required | Path to the xlsx submissions file |
| `--output` | `<xlsx_name>_results.json` | Output JSON file path |
| `--model` | `unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit` | HuggingFace model ID |
| `--no-4bit` | off | Load in BF16 instead of 4-bit |
| `--skip-vlm` | off | Build metadata JSON without running the model |

### Output

```json
{
  "processed_at": "2026-06-01T10:00:00Z",
  "source_file": "submissions.xlsx",
  "total_records": 2,
  "records": [
    {
      "timestamp": "5-16-2026 15:32:37",
      "email": "customer@example.com",
      "name": "SAMPLE CUSTOMER",
      "phone": "9000000000",
      "area": "",
      "meter_number": "",
      "personal_kyc": {
        "source_url": "https://drive.google.com/open?id=...",
        "extraction": {
          "id_type": "driving_license",
          "address": null,
          "confidence": 0.4,
          "warnings": []
        }
      },
      "address_kyc": {
        "source_url": "https://drive.google.com/open?id=...",
        "extraction": {
          "id_type": "electricity_bill",
          "address": "NO 18 SAMPLE STREET EXAMPLE NAGAR COIMBATORE 641000",
          "confidence": 0.92,
          "warnings": []
        }
      }
    }
  ]
}
```

---

## Running on Google Colab

```python
# Cell 1 — Install
!pip install transformers accelerate bitsandbytes Pillow huggingface-hub pandas openpyxl requests -q

# Cell 2 — Upload extract.py via the Files panel, then run
# Model downloads automatically (~6 GB) on first call
!python /content/extract.py --image /content/your_document.jpg
```

For batch processing, upload both `extract.py` and `process_submissions.py`:

```python
!python /content/process_submissions.py /content/submissions.xlsx
```

---

## Hardware Reference

| GPU | VRAM | Mode | Works? |
|---|---|---|---|
| RTX 3060 (laptop) | 6 GB | 4-bit (default) | Yes — use pre-quantised model only |
| RTX 3090 / 4090 | 24 GB | 4-bit or BF16 | Yes |
| Colab T4 | 16 GB | 4-bit | Yes (recommended for POC) |
| Colab A100 | 40 GB | BF16 (`--no-4bit`) | Yes |
| CPU only | — | — | Very slow, not recommended |
