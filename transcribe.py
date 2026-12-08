"""Local speech-to-text transcription using Cohere Transcribe 2 (Hugging Face Transformers)."""

import argparse
import sys
import time
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
DEMO_AUDIO_URL = (
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/"
    "resolve/main/fleurs_en_us_test_0346.wav"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe audio locally using Cohere Transcribe 2."
    )
    parser.add_argument(
        "audio",
        nargs="?",
        default=None,
        help="Path or URL to an audio file (.wav, .flac, .ogg, etc.).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run transcription on a built-in Hugging Face sample audio URL.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"Hugging Face model ID (default: {DEFAULT_MODEL}). "
            "Use CohereLabs/cohere-transcribe-2.0 for the 2B model."
        ),
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional ISO-639-1 language code (e.g., en, de, fr, ja). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--mode",
        choices=["clean", "verbatim"],
        default="clean",
        help="Transcript mode: 'clean' removes fillers, 'verbatim' keeps as-spoken text (default: clean).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run inference on (default: auto).",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> tuple[str, torch.dtype]:
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def main() -> int:
    args = parse_args()
    audio_source = DEMO_AUDIO_URL if args.demo else args.audio
    if not audio_source:
        print("Error: provide an audio file path/URL or pass --demo.", file=sys.stderr)
        return 1

    device, dtype = resolve_device(args.device)
    print(f"Loading model '{args.model}' on {device} ({dtype})...")
    t0 = time.perf_counter()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()
    print(f"Model loaded in {time.perf_counter() - t0:.2f}s")

    request_kwargs: dict = {"audio": audio_source}
    if args.language:
        request_kwargs["language"] = args.language
    if args.mode:
        request_kwargs["transcript_mode"] = args.mode

    inputs = processor.apply_transcription_request(**request_kwargs).to(device, dtype=dtype)

    print(f"Transcribing: {audio_source}")
    t1 = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs)

    decode_kwargs: dict = {"skip_special_tokens": True}
    if "audio_chunk_index" in inputs:
        decode_kwargs["audio_chunk_index"] = inputs["audio_chunk_index"]

    transcript = processor.decode(outputs, **decode_kwargs)
    if isinstance(transcript, list):
        transcript = transcript[0]

    print(f"Done in {time.perf_counter() - t1:.2f}s\n")
    print("--- Transcript ---")
    print(transcript)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
