"""
Llama 3.2-11B Vision Instruct address extractor via HuggingFace Transformers.
Feeds images directly to the model — no OCR step needed.

Usage:
    # Image mode (recommended)
    python extract.py --image front_of_id.jpg

    # Text mode (debug — skips vision)
    python extract.py --text "Name: John\nAddress: 12 Anna Nagar, Chennai 600040"

    # Full precision (A100 / H100 only — needs ~22 GB VRAM)
    python extract.py --image front_of_id.jpg --no-4bit

Notes:
    - Default model is unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit — no HF account needed.
    - First run downloads ~6 GB of model weights (cached after that).
    - Pre-quantized to 4-bit so --no-4bit has no effect with the default model.
"""

import re
import sys
import json
import argparse

_DEFAULT_MODEL = "unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit"

_IMAGE_PROMPT = """\
You are a data extraction API. Extract fields from this Indian identity document image.

Rules:
- Classify id_type as "driving_license" if you see: DL, RTO, driving licence, transport, motor vehicle, MCWG, LMV, COV, badge
- Classify id_type as "voter_id" if you see: election commission, EPIC, voter, electoral
- Classify id_type as "pan_card" if you see: permanent account number, income tax, PAN
- Classify id_type as "electricity_bill" if you see: electricity, TNEB, BESCOM, units consumed, meter no
- confidence means how complete and clearly readable the address is (1.0 = full address clearly visible)

Output a single raw JSON object. No prose, no markdown, no explanation. Start your response with {{ and end with }}.

{{"id_type": "<driving_license|voter_id|pan_card|electricity_bill|unknown>", "address": "<full address as printed or null>", "confidence": <0.0-1.0>, "warnings": []}}"""

_TEXT_PROMPT = """\
You are a data extraction API. Extract fields from this Indian identity document OCR text.

OCR TEXT:
{text}

Rules:
- Classify id_type as "driving_license" if you see: DL, RTO, driving licence, transport, motor vehicle
- Classify id_type as "voter_id" if you see: election commission, EPIC, voter, electoral
- Classify id_type as "pan_card" if you see: permanent account number, income tax, PAN
- Classify id_type as "electricity_bill" if you see: electricity, TNEB, BESCOM, units consumed
- confidence means how complete and clearly readable the address is (1.0 = full address clearly visible)

Output a single raw JSON object. No prose, no markdown, no explanation. Start your response with {{ and end with }}.

{{"id_type": "<driving_license|voter_id|pan_card|electricity_bill|unknown>", "address": "<full address as printed or null>", "confidence": <0.0-1.0>, "warnings": []}}"""


def load_model(model_id: str = _DEFAULT_MODEL, load_in_4bit: bool = True):
    import torch
    from transformers import MllamaForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

    print(f"Loading model: {model_id} ({'4-bit' if load_in_4bit else 'BF16'}) ...")

    kwargs = {"device_map": "auto"}

    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = MllamaForConditionalGeneration.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def _decode_response(model, processor, inputs) -> str:
    output_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    # Strip the input tokens — return only the newly generated part
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


def _parse(raw: str) -> dict:
    # 1. Try the whole response as-is
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    # 2. Extract from ```json ... ``` or ``` ... ``` fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    # 3. Find the last {...} block in the response (model often puts JSON at the end)
    for match in reversed(list(re.finditer(r"\{[^{}]*\}", raw, re.DOTALL))):
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            continue

    return {
        "id_type": "unknown",
        "address": None,
        "confidence": 0.0,
        "warnings": ["llm_json_parse_error"],
        "_raw_response": raw,
    }


def extract_from_image(model, processor, image_path: str) -> dict:
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": _IMAGE_PROMPT},
            ],
        }
    ]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(image, input_text, add_special_tokens=False, return_tensors="pt").to(model.device)
    return _parse(_decode_response(model, processor, inputs))


def extract_from_text(model, processor, ocr_text: str) -> dict:
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": _TEXT_PROMPT.format(text=ocr_text)}],
        }
    ]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(input_text, add_special_tokens=False, return_tensors="pt").to(model.device)
    return _parse(_decode_response(model, processor, inputs))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Extract address from Indian ID document using Llama 3.2-11B Vision"
    )
    parser.add_argument("--model", default=_DEFAULT_MODEL, help="HuggingFace model ID or local path")
    parser.add_argument("--image", help="Path to ID document image")
    parser.add_argument("--text", help="Raw OCR text (debug mode, skips vision)")
    parser.add_argument("--no-4bit", action="store_true", help="Load in BF16 instead of 4-bit (needs ~22 GB VRAM)")
    args = parser.parse_args()

    if not args.image and not args.text:
        parser.error("Provide either --image or --text")

    model, processor = load_model(args.model, load_in_4bit=not args.no_4bit)

    if args.image:
        result = extract_from_image(model, processor, args.image)
    else:
        result = extract_from_text(model, processor, args.text)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
