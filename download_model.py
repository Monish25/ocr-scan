"""
Download Llama 3.2-11B Vision Instruct GGUF weights from Hugging Face.
Downloads both the main model and the multimodal projector (mmproj).

Usage:
    python download_model.py                # Q4_K_M — ~5.96 GB (recommended)
    python download_model.py --quant Q8_0   # ~10.4 GB — near-lossless
"""

import argparse
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    raise SystemExit("Run: pip install huggingface-hub")

_REPO_ID = "leafspark/Llama-3.2-11B-Vision-Instruct-GGUF"
_MMPROJ_FILE = "Llama-3.2-11B-Vision-Instruct-mmproj.f16.gguf"  # 1.94 GB

_QUANT_FILES: dict[str, tuple[str, str]] = {
    "Q4_K_M": ("Llama-3.2-11B-Vision-Instruct.Q4_K_M.gguf", "~5.96 GB"),
    "Q8_0":   ("Llama-3.2-11B-Vision-Instruct.Q8_0.gguf",   "~10.4 GB"),
}

_MODELS_DIR = Path(__file__).parent / "models"


def download(quant: str = "Q4_K_M") -> tuple[Path, Path]:
    filename, size = _QUANT_FILES[quant]
    _MODELS_DIR.mkdir(exist_ok=True)

    print(f"Downloading main model: {filename} ({size}) ...")
    model_path = hf_hub_download(
        repo_id=_REPO_ID,
        filename=filename,
        local_dir=str(_MODELS_DIR),
    )

    print(f"Downloading multimodal projector: {_MMPROJ_FILE} (~1.94 GB) ...")
    mmproj_path = hf_hub_download(
        repo_id=_REPO_ID,
        filename=_MMPROJ_FILE,
        local_dir=str(_MODELS_DIR),
    )

    print(f"\nDone.")
    print(f"  Model:  {model_path}")
    print(f"  Mmproj: {mmproj_path}")
    print(f"\nRun extraction with:")
    print(f"  python extract.py \\")
    print(f"    --model {model_path} \\")
    print(f"    --mmproj {mmproj_path} \\")
    print(f"    --image <image_path> \\")
    print(f"    --gpu-layers 99")

    return Path(model_path), Path(mmproj_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Llama 3.2-11B Vision Instruct GGUF")
    parser.add_argument(
        "--quant",
        choices=list(_QUANT_FILES),
        default="Q4_K_M",
        help="Quantization level (default: Q4_K_M)",
    )
    args = parser.parse_args()
    download(args.quant)


if __name__ == "__main__":
    main()
