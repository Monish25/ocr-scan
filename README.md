# ocr-scan

**Pull the address out of Indian ID document photos with a vision-language model. There is no OCR step.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/model-Llama%203.2%2011B%20Vision-0467DF)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-FFD21E)
![Runs locally](https://img.shields.io/badge/inference-local%20GPU-success)

`ocr-scan` takes a phone photo of an identity or address-proof document (driving licence, voter ID, PAN card or electricity bill) and returns clean JSON: the document type, the full address as printed, a confidence score and any warnings. It sends the raw image straight to **Meta Llama 3.2 11B Vision Instruct**, running locally in 4-bit through Hugging Face Transformers. There's no OCR engine, layout parser or regex rule set to maintain.

```text
photo of ID  ──►  Llama 3.2 11B Vision (4-bit, local GPU)  ──►  {"id_type": ..., "address": ..., "confidence": ...}
```

---

## Contents

- [What it does](#what-it-does)
- [Why a vision model instead of OCR?](#why-a-vision-model-instead-of-ocr)
- [Supported documents and languages](#supported-documents-and-languages)
- [Quick start](#quick-start)
- [Sample input and output](#sample-input-and-output)
- [Use it from Python](#use-it-from-python)
- [Batch processing from a spreadsheet](#batch-processing-from-a-spreadsheet)
- [Output schema](#output-schema)
- [How it works](#how-it-works)
- [Hardware](#hardware)
- [Privacy](#privacy)
- [Known limitations](#known-limitations)
- [Project structure](#project-structure)
- [Model licence](#model-licence)

---

## What it does

KYC and onboarding flows often need a customer's address from a document *photo*, not a clean scan. Those photos are skewed, blurred, glared, cropped, and laid out differently by every issuing authority. This project handles that in **one model call per image**:

1. **Classifies** the document (`driving_license`, `voter_id`, `pan_card`, `electricity_bill` or `unknown`).
2. **Finds and transcribes** the address block as printed, ignoring the name, ID number, dates and other fields.
3. **Scores** how complete and readable the address was (`confidence`, 0–1), so low scores can go to manual review.
4. **Returns strict JSON.** A defensive parser recovers the JSON even when the model wraps it in prose or markdown.

It ships with:

- a CLI and importable functions (`extract.py`)
- a batch runner that reads a submissions spreadsheet, downloads each linked document from Google Drive and extracts addresses for every row (`process_submissions.py`)

---

## Why a vision model instead of OCR?

The classic approach is a pipeline: preprocess the image → run OCR → use regexes or NER to find the address in the text → classify the document. Each stage has its own failure modes, and the errors compound.

| | Classic OCR pipeline | Vision-language model (this repo) |
|---|---|---|
| **Stages** | Preprocess → OCR → field rules → classifier | One `generate()` call |
| **Finding the address** | Keyword/regex rules per layout, which break on new layouts | The model reads labels and layout the way a person would |
| **Error propagation** | An OCR misread (`0`↔`O`, a dropped line) feeds every later stage | No intermediate text to corrupt |
| **Document type** | Separate rules or a separate model | Same call, same prompt |
| **New document layout** | New rules and new tests | Often works unchanged. Add keywords to the prompt if not |
| **Compute** | Runs on CPU, fast | GPU, seconds per image |
| **Typical failure** | Garbled or missing text | A fluent but *wrong* transcription (hallucination) |

**Trade-off, stated plainly:** the VLM swaps brittle rules for a heavier model that can occasionally produce confident, plausible text that isn't on the page. That's why every result carries a `confidence` score and why low-confidence results should go to a human. Classic OCR is still the better choice for very high volume on CPU, for character-level bounding boxes, or for fully deterministic, auditable text output.

---

## Supported documents and languages

| Document | Recognised by (keywords in the prompt) | Notes |
|---|---|---|
| Driving licence | DL, RTO, Transport, MCWG, LMV, COV, badge | Address may be on either side. Pass the side that shows it |
| Voter ID (EPIC) | Election Commission, EPIC, electoral | Address is usually on the back |
| PAN card | Permanent Account Number, Income Tax | **PAN cards carry no address.** Expect `"address": null`. Classification still works |
| Electricity bill | electricity, units consumed, meter no, utility names (e.g. TNEB, BESCOM) | Use the page that shows the service address |
| Anything else | n/a | Returned as `unknown`. Aadhaar has no dedicated class (see [limitations](#known-limitations)) |

**Languages:** English is the supported path. Meta's model card lists English as the only officially supported language for image+text tasks. Documents with Tamil or other Indian-script text are handled best-effort. The model often still reads the English or transliterated address block, but accuracy on non-Latin scripts hasn't been benchmarked.

---

## Quick start

**Requirements:** Python 3.10+, an NVIDIA GPU with about 8 GB of VRAM (see [Hardware](#hardware)), and about 7 GB of free disk for the model weights.

```bash
git clone https://github.com/Monish25/ocr-scan.git
cd ocr-scan

# 1. Install a CUDA build of PyTorch for your platform first: https://pytorch.org/get-started/locally/
# 2. Then the project dependencies
pip install -r requirements.txt

# 3. Run on the bundled synthetic sample
python extract.py --image samples/sample_electricity_bill.png
```

The first run downloads the pre-quantised 4-bit weights (about 6 GB) from Hugging Face into your local cache. It doesn't need an account or token, because the default model is the public [`unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit`](https://huggingface.co/unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit) repo.

### CLI options

```bash
python extract.py --image path/to/document.jpg            # vision mode (main use)
python extract.py --text "Service Address: NO 18, SAMPLE STREET, EXAMPLE NAGAR, COIMBATORE - 641000"   # text-only debug mode
python extract.py --image doc.jpg --model unsloth/Llama-3.2-11B-Vision-Instruct --no-4bit         # full precision, ~22 GB VRAM
```

| Flag | Default | Description |
|---|---|---|
| `--image` | n/a | Path to a document photo (JPG, PNG, WEBP, anything Pillow opens) |
| `--text` | n/a | Already-extracted text. Skips vision and tests the extraction prompt on its own |
| `--model` | `unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit` | Any Hugging Face model ID or local path for a Llama 3.2 Vision (Mllama) checkpoint |
| `--no-4bit` | off | Load in BF16 instead. **Has no effect on the default model**, whose weights are already 4-bit, so pair it with a full-precision `--model` |

### Google Colab

A free T4 runtime is enough:

```python
!git clone https://github.com/Monish25/ocr-scan.git
%cd ocr-scan
!pip install -q -r requirements.txt
!python extract.py --image samples/sample_electricity_bill.png
```

---

## Sample input and output

The input is [`samples/sample_electricity_bill.png`](samples/sample_electricity_bill.png). It's a **completely synthetic** document produced by [`samples/make_sample.py`](samples/make_sample.py): the utility, customer, numbers and address are all made up. This repo contains no real identity documents or personal data.

![Synthetic sample electricity bill marked SPECIMEN](samples/sample_electricity_bill.png)

```bash
python extract.py --image samples/sample_electricity_bill.png
```

```json
{
  "id_type": "electricity_bill",
  "address": "NO 18, SAMPLE STREET, EXAMPLE NAGAR, COIMBATORE - 641000",
  "confidence": 0.95,
  "warnings": []
}
```

> The output above is **illustrative**: it shows the exact output format and what a correct extraction of this sample looks like. Decoding is greedy, so the same image, model and hardware give the same result each run, but the confidence value you see may differ.

When the model's reply can't be parsed as JSON, you still get a well-formed object, with the raw text kept for debugging:

```json
{
  "id_type": "unknown",
  "address": null,
  "confidence": 0.0,
  "warnings": ["llm_json_parse_error"],
  "_raw_response": "<raw model output>"
}
```

---

## Use it from Python

Loading the model takes a while, so load it once and reuse it:

```python
from extract import load_model, extract_from_image, extract_from_text

model, processor = load_model()   # defaults to the 4-bit model; call once per process

for path in ["samples/sample_electricity_bill.png", "docs_in/voter_id_back.jpg"]:
    result = extract_from_image(model, processor, path)
    print(result["id_type"], result["address"], result["confidence"])
```

`load_model(model_id=..., load_in_4bit=True)`, `extract_from_image(model, processor, image_path)` and `extract_from_text(model, processor, ocr_text)` are the public API, and every call returns a plain `dict`.

---

## Batch processing from a spreadsheet

`process_submissions.py` handles a common real-world setup: customers submit documents through a form, and you get an `.xlsx` export with one row per submission and Google Drive links to the uploaded files.

```bash
python process_submissions.py submissions.xlsx                       # → submissions_results.json
python process_submissions.py submissions.xlsx --output out.json
python process_submissions.py submissions.xlsx --skip-vlm            # test Drive downloads without loading the model
```

For each row it downloads the two document links to a **temporary directory** (deleted when the run ends) and runs `extract_from_image` on each. It writes one JSON file containing the row's form fields plus an `extraction` block per document.

- **Required columns (exact names):** `Personal KYC (Except AADHAR)` and `Address KYC (Except AADHAR)`, each holding a Google Drive link.
- **Copied through as metadata:** `Timestamp`, `Email Address`, `Name`, `Registered Phone number`, `Area`, `Meter Number`.
- **Column names are hard-coded** in the `COL_*` constants at the top of the script. A missing column gives empty values without any warning, so edit those constants to match your sheet.
- Drive files must be shared as **"Anyone with the link"**. Private files fail with `download_failed`.
- The results file contains whatever personal data the spreadsheet holds, so treat it as sensitive. `.gitignore` already excludes `*.xlsx` and `*_results.json`.

---

## Output schema

| Field | Type | Meaning |
|---|---|---|
| `id_type` | string | `driving_license`, `voter_id`, `pan_card`, `electricity_bill` or `unknown` |
| `address` | string or `null` | The full address as printed. `null` if none is found |
| `confidence` | float, 0.0–1.0 | The model's own rating of how complete and legible the address is. This is **not** a calibrated probability |
| `warnings` | list of strings | Free-form flags from the model (e.g. `blurry_image`, `partial_address`). The parser adds `llm_json_parse_error` when the reply can't be parsed |
| `_raw_response` | string | Only present on parse failure. Holds the unparsed model output |

To fit this into an existing pipeline, a reasonable starting rule is `confidence >= 0.6` → accept, otherwise → manual review. Tune the threshold on your own labelled data.

---

## How it works

```mermaid
flowchart LR
    A["Document photo"] --> B["AutoProcessor<br/>image + extraction prompt<br/>(chat template)"]
    B --> C["Llama 3.2 11B Vision<br/>4-bit · greedy decoding<br/>max 512 new tokens"]
    C --> D{"3-pass JSON parser"}
    D -->|"1 · whole reply"| E["dict"]
    D -->|"2 · fenced json block"| E
    D -->|"3 · last brace block"| E
    D -->|"all fail"| F["error object +<br/>_raw_response"]
```

Design decisions worth calling out:

- **The prompt makes the model an API, not a chatbot.** It opens with *"You are a data extraction API"*, gives explicit Indian-document keywords per class (RTO, COV, MCWG, LMV, EPIC, etc.), redefines `confidence` as *address legibility* so the model doesn't treat it as ML certainty, and ends with the exact JSON shape so the model copies the format.
- **Greedy decoding** (`do_sample=False`) gives reproducible results for the same input, which you want in a KYC pipeline.
- **A defensive parser.** Despite the instructions, the model sometimes adds prose or markdown fences. The parser tries the raw reply, then a ```` ```json ```` fence, then the *last* `{...}` block, and only then returns a structured error. A single `json.loads()` would turn every one of those replies into a failure.
- **4-bit pre-quantised weights** (bitsandbytes) cut VRAM from about 22 GB to about 7 GB, so an 11B vision model fits on a free Colab T4 or a consumer GPU.
- **Transformers over llama.cpp.** The project started on `llama-cpp-python` with GGUF weights (the legacy `download_model.py` is left from that). Its Llama 3.2 Vision chat handler broke in the 0.3.x releases, so inference moved to Hugging Face Transformers' `MllamaForConditionalGeneration`, which has first-class support for this architecture.

---

## Hardware

| Setup | VRAM | Mode | Status |
|---|---|---|---|
| RTX 3060 Laptop | 6 GB | 4-bit (default) | Tight. Use the default pre-quantised model and close other GPU apps |
| Google Colab free (T4) | 16 GB | 4-bit | Recommended for trying it out |
| RTX 3090 / 4090 | 24 GB | 4-bit or BF16 | Comfortable |
| Colab Pro / A100 | 40–80 GB | BF16 (`--no-4bit` + full-precision model) | Fastest, full precision |
| CPU only | n/a | n/a | Not practical. 4-bit bitsandbytes inference expects a CUDA GPU |

Rough timings on a T4: a few seconds per image once the model is loaded (about 3–8 s), with the first call slower. Load the model once and keep it in memory. Don't start the CLI per image.

---

## Privacy

Identity documents are sensitive personal data, so the design keeps them local:

- **Inference is fully local.** After the one-time weight download, no image or extracted text leaves the machine. Set `HF_HUB_OFFLINE=1` so model loading never contacts the Hugging Face Hub.
- **No document storage.** The CLI reads the image you point it at. Batch mode keeps downloaded images in a temporary directory that is deleted when the run ends.
- **Nothing real in this repo.** The only sample document is synthetic and watermarked *SPECIMEN*, and `.gitignore` blocks common image and spreadsheet formats so real documents aren't committed by accident.

(Batch mode does contact Google Drive, because that's where the submitted documents live.)

---

## Known limitations

- **No formal accuracy benchmark yet.** The project hasn't been evaluated on a labelled test set, so treat it as a strong prototype, not a validated production system.
- **Hallucination risk.** On blurry or partially cropped images the model can produce a plausible-looking but wrong address. Route low-confidence results to a human.
- **Confidence isn't calibrated.** It's the model's self-assessment. Use it as a relative signal, and set thresholds from your own data.
- **English-first.** Tamil and other Indian scripts are best-effort, as described above.
- **One image per call.** Two-sided cards and multi-page bills need the caller to pick the side or page with the address.
- **The address is one string.** It isn't yet split into house number, street, city and PIN code.
- **No Aadhaar handling.** Aadhaar has no class, so it comes back as `unknown` or gets misclassified. If your flow must reject Aadhaar, add a check on `id_type` and the content.
- **Speed.** Seconds per image on a GPU. That's fine for back-office batches, but real-time use needs a persistent model server.
- **Handwritten addresses are untested.**

---

## Project structure

```text
ocr-scan/
├── extract.py               # model loading, prompts, inference, 3-pass JSON parser, CLI
├── process_submissions.py   # xlsx + Google Drive batch runner
├── samples/
│   ├── make_sample.py       # generates the synthetic sample document
│   └── sample_electricity_bill.png
├── docs/
│   └── 2026-06-01-vlm-implementation-technical.md   # deeper technical notes
├── download_model.py        # legacy GGUF downloader from the llama.cpp prototype (unused)
└── requirements.txt
```

---

## Model licence

The model weights aren't included in this repo; they download from Hugging Face. Using them is governed by Meta's **Llama 3.2 Community License** and **Acceptable Use Policy**. Among other terms, the Acceptable Use Policy doesn't grant rights to the *multimodal* Llama 3.2 models to individuals domiciled in the EU or companies with their principal place of business there, though end users of products built on them are exempt. Read both documents before any commercial use.
