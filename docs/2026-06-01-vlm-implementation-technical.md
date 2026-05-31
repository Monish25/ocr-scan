# VLM Address Extraction — Technical Documentation

**Date:** June 2026  
**Scope:** `vlm/` module — Meta Llama 3.2-11B Vision implementation  
**Status:** POC / Active Development  

---

## 1. Overview

This module extracts structured address information from Indian identity document photographs using Meta's Llama 3.2-11B Vision Instruct model. The model receives a raw image and returns a JSON object containing the document type, address, confidence score, and any warnings — in a single inference pass with no intermediate OCR step.

**Supported document types:**
- Driving Licence (DL / RTO)
- Voter ID (EPIC)
- PAN Card
- Electricity Bill (TNEB, BESCOM, etc.)

**Supported languages:** English, Tamil (and other South Asian scripts natively)

---

## 2. Architecture

```
[Image File]
     │
     ▼
[extract.py]
     │
     ├─ Encodes image as base64
     ├─ Builds chat message with system prompt + image + extraction prompt
     ├─ Calls MllamaForConditionalGeneration.generate()
     └─ Parses JSON from model response
     │
     ▼
[JSON Output]
{
  "id_type": "driving_license",
  "address": "NO 18 SAMPLE STREET EXAMPLE NAGAR COIMBATORE 641000",
  "confidence": 0.92,
  "warnings": []
}
```

**Key design decisions:**
- No OCR step — the model reads the image directly. This eliminates OCR error propagation and handles degraded/blurry images more robustly.
- No preprocessing pipeline — the model handles orientation, contrast, and layout natively.
- Greedy decoding (`do_sample=False`, `temperature=0`) for deterministic, reproducible outputs.
- JSON extracted with a three-pass parser that handles prose-wrapped responses from the model.

---

## 3. File Structure

```
vlm/
├── extract.py          — Main inference script
├── download_model.py   — GGUF model downloader (legacy, not used by extract.py)
├── requirements.txt    — Python dependencies
├── models/             — Model weight cache (gitignored)
└── .gitignore
```

---

## 4. Dependencies

| Package | Purpose | Version |
|---|---|---|
| `transformers` | Model loading and inference | >= 4.45.0 |
| `accelerate` | Device mapping (`device_map="auto"`) | >= 0.30.0 |
| `bitsandbytes` | 4-bit quantisation for consumer GPUs | >= 0.43.0 |
| `Pillow` | Image loading | >= 10.0.0 |
| `huggingface-hub` | Model download | >= 0.24.0 |

Install:
```bash
pip install transformers accelerate bitsandbytes Pillow huggingface-hub
```

---

## 5. Model

| Property | Value |
|---|---|
| **Model** | Meta Llama 3.2-11B Vision Instruct |
| **HuggingFace repo (used)** | `unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit` |
| **HuggingFace repo (full precision)** | `unsloth/Llama-3.2-11B-Vision-Instruct` |
| **Original source** | `meta-llama/Llama-3.2-11B-Vision-Instruct` |
| **Architecture** | MllamaForConditionalGeneration |
| **Context window** | 128K tokens |
| **Default quantisation** | 4-bit (bnb) — pre-quantised in the default repo |
| **VRAM required (4-bit)** | ~7 GB |
| **VRAM required (BF16)** | ~22 GB |
| **Licence** | Meta Llama 3.2 Community Licence (commercial use permitted) |
| **Access** | Public — no HuggingFace token required for `unsloth` repo |

---

## 6. Usage

### Command line

```bash
# Image mode — model reads the document photograph directly
python vlm/extract.py --image images/front_of_id.jpg

# Text mode — pass pre-extracted OCR text (debug / testing only)
python vlm/extract.py --text "Name: John Doe\nAddress: 12 Anna Nagar, Chennai 600040"

# Override model
python vlm/extract.py --image images/front_of_id.jpg \
    --model unsloth/Llama-3.2-11B-Vision-Instruct

# Full precision — A100/H100 only
python vlm/extract.py --image images/front_of_id.jpg --no-4bit
```

### Programmatic (notebook / server)

```python
from vlm.extract import load_model, extract_from_image, extract_from_text

# Load once — keep in memory between calls
model, processor = load_model("unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit")

# Call repeatedly without reloading
result = extract_from_image(model, processor, "images/front_of_id.jpg")
result = extract_from_image(model, processor, "images/voter_id.jpg")
```

---

## 7. Output Schema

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
| `id_type` | string | Document classification. One of: `driving_license`, `voter_id`, `pan_card`, `electricity_bill`, `unknown` |
| `address` | string or null | Complete mailing address as printed on the document. `null` if not found. |
| `confidence` | float (0.0–1.0) | Model's self-assessed confidence in the completeness and clarity of the extracted address |
| `warnings` | array of strings | Issues observed. Common values: `blurry_image`, `partial_address`, `tamil_content`, `llm_json_parse_error` |

**Error response** (when JSON parsing fails):
```json
{
  "id_type": "unknown",
  "address": null,
  "confidence": 0.0,
  "warnings": ["llm_json_parse_error"],
  "_raw_response": "<raw model output for debugging>"
}
```

---

## 8. Prompt Design

Two prompts are used — one for image input, one for text input.

### Image prompt (primary)

The prompt instructs the model to behave as a "data extraction API" rather than a conversational assistant. Key elements:

- Explicit classification rules for each `id_type` with Indian-specific keywords (RTO, TNEB, EPIC, etc.)
- `confidence` redefined as "how complete and clearly readable the address is" — prevents the model from interpreting it as ML confidence
- Ends with the expected JSON shape inline, which anchors the model's output format

### Response parsing (three-pass)

Models do not always return clean JSON. The parser attempts three strategies in order:

1. Parse the full response directly
2. Extract from a ` ```json ``` ` markdown fence
3. Find the last `{...}` block in the response using regex

This handles the common failure mode where the model produces prose explanation followed by JSON at the end.

---

## 9. Hardware Requirements

| Environment | GPU | VRAM | Quantisation | Notes |
|---|---|---|---|---|
| Local workstation | RTX 3060 | 6 GB | 4-bit | Tight — use pre-quantised model only |
| Local workstation | RTX 3090 / 4090 | 24 GB | 4-bit or BF16 | Comfortable |
| Google Colab (free) | T4 | 16 GB | 4-bit | Recommended deployment for POC |
| Google Colab (Pro) | A100 | 40 GB | BF16 | Full precision, fastest |
| On-premise server | A100 80GB | 80 GB | BF16 | Production target |

---

## 10. Google Colab Deployment

### Setup cells

```python
# Cell 1 — Install dependencies
!pip install transformers accelerate bitsandbytes Pillow huggingface-hub -q
```

```python
# Cell 2 — Upload extract.py via Files panel, then run
# Model auto-downloads on first call (~6 GB, cached for session duration)
!python /content/extract.py --image /content/your_document.jpg
```

### Persistent inference within a session

To avoid reloading the model between calls, import and call directly:

```python
import sys
sys.path.insert(0, "/content")
from extract import load_model, extract_from_image

model, processor = load_model()  # loads once

# Process multiple images
for path in ["/content/id1.jpg", "/content/id2.jpg"]:
    result = extract_from_image(model, processor, path)
    print(result)
```

The model stays in GPU memory for the lifetime of the runtime session. No reload cost between calls.

---

## 11. Known Limitations

| Limitation | Detail |
|---|---|
| **Aadhaar cards** | Not explicitly rejected in this module. Add a post-processing check on `id_type` if rejection is required. |
| **Multi-page documents** | Single image only. Electricity bills spanning multiple pages require the caller to select the page containing the address. |
| **Confidence calibration** | The model's self-reported confidence is not statistically calibrated. Use it as a relative signal, not an absolute probability. A threshold of 0.6 is a reasonable starting point for routing to manual review. |
| **Handwritten addresses** | Not tested. Performance on handwritten content is unknown. |
| **Non-Indian documents** | Prompts and classification labels are tuned for Indian identity documents only. |
| **Inference time** | First call after load: 5–15s on T4. Subsequent calls: 3–8s. Not suitable for real-time interactive flows without a persistent server. |

---

## 12. Known Issues

| Issue | Status |
|---|---|
| `llama-cpp-python 0.3.x` — `Llama3VisionAlpha` crashes with `AttributeError: 'LlamaModel' object has no attribute 'sampler'` | **Resolved** — switched to HuggingFace `transformers`. llama-cpp-python is no longer used. |
| Model returns prose + JSON instead of JSON only | **Mitigated** — three-pass parser extracts JSON from anywhere in the response. Prompt updated to reduce frequency. |
| `id_type` classified as `unknown` for RTO/DL documents | **Resolved** — RTO, COV, MCWG, LMV keywords added to classification rules in prompt. |

---

## 13. Integration Notes

The output schema is intentionally compatible with the existing pipeline's JSON contract:

```
status         → derive from confidence (>= 0.6: "success", else: "partial")
id_type        → direct mapping
address        → maps to addr["raw"]
confidence     → maps to address_confidence
warnings       → pass through
```

Aadhaar rejection, if required, should be implemented as a post-processing gate on the returned `id_type` field.

---

*Related documents:*  
*— Management pitch: `2026-06-01-llama-vision-management-pitch.md`*  
*— Design ideation (all approaches): `2026-06-01-vlm-address-extraction-design.md`*
