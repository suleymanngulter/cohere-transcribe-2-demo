"""Local speech-to-text transcription using Cohere Transcribe 2 (Hugging Face Transformers)."""

import argparse
import sys
import time
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
SAMPLE_RATE = 16000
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
        "--mic",
        action="store_true",
        help="Record audio live from your microphone and transcribe it.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional fixed recording duration in seconds for --mic (default: press Enter to stop).",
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


def transcribe_audio(
    processor: AutoProcessor,
    model: AutoModelForSpeechSeq2Seq,
    audio_input: str | np.ndarray,
    language: str | None,
    mode: str,
    device: str,
    dtype: torch.dtype,
) -> tuple[str, float]:
    """Run model inference on an audio path/URL or 16 kHz mono numpy array."""
    inputs = processor.apply_transcription_request(
        audio=audio_input,
        language=language,
        transcript_mode=mode,
    ).to(device, dtype=dtype)

    t0 = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    elapsed = time.perf_counter() - t0

    decode_kwargs: dict = {"skip_special_tokens": True}
    if "audio_chunk_index" in inputs:
        decode_kwargs["audio_chunk_index"] = inputs["audio_chunk_index"]

    transcript = processor.decode(outputs, **decode_kwargs)
    if isinstance(transcript, list):
        transcript = transcript[0]
    return transcript, elapsed


def record_from_mic(duration: float | None) -> np.ndarray | None:
    """Record 16 kHz mono float32 audio from the default microphone."""
    import sounddevice as sd

    if duration is not None:
        print(f"Recording for {duration:.1f}s... Speak now!")
        frames = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        return frames.squeeze()

    chunks: list[np.ndarray] = []

    def callback(indata: np.ndarray, frames_count: int, time_info: object, status: object) -> None:
        if status:
            print(f"[audio warning] {status}", file=sys.stderr)
        chunks.append(indata.copy())

    input("Press Enter to start recording (or Ctrl+C to quit)...")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        input("Recording... Press Enter to stop.")

    if not chunks:
        return None
    return np.concatenate(chunks, axis=0).squeeze()


def run_mic_loop(
    processor: AutoProcessor,
    model: AutoModelForSpeechSeq2Seq,
    args: argparse.Namespace,
    device: str,
    dtype: torch.dtype,
) -> int:
    print("\nLive microphone mode ready.")
    try:
        while True:
            audio_np = record_from_mic(args.duration)
            if audio_np is None or len(audio_np) < SAMPLE_RATE * 0.2:
                print("Recording too short, skipping.\n")
                continue

            print(f"Captured {len(audio_np) / SAMPLE_RATE:.2f}s of audio. Transcribing...")
            transcript, elapsed = transcribe_audio(
                processor, model, audio_np, args.language, args.mode, device, dtype
            )
            print(f"Done in {elapsed:.2f}s\n--- Transcript ---\n{transcript}\n")
            if args.duration is not None:
                break
    except KeyboardInterrupt:
        print("\nExiting microphone mode.")
    return 0


def main() -> int:
    args = parse_args()
    if not args.mic and not args.demo and not args.audio:
        print("Error: provide an audio file path/URL, --demo, or --mic.", file=sys.stderr)
        return 1

    device, dtype = resolve_device(args.device)
    print(f"Loading model '{args.model}' on {device} ({dtype})...")
    t0 = time.perf_counter()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()
    print(f"Model loaded in {time.perf_counter() - t0:.2f}s")

    if args.mic:
        return run_mic_loop(processor, model, args, device, dtype)

    audio_source = DEMO_AUDIO_URL if args.demo else args.audio
    print(f"Transcribing: {audio_source}")
    transcript, elapsed = transcribe_audio(
        processor, model, audio_source, args.language, args.mode, device, dtype
    )
    print(f"Done in {elapsed:.2f}s\n")
    print("--- Transcript ---")
    print(transcript)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
