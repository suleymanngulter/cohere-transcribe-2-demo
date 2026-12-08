"""Local speech-to-text transcription using Cohere Transcribe 2 (Hugging Face Transformers)."""

import argparse
from dataclasses import dataclass
import sys
import time
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
SAMPLE_RATE = 16000
MIN_AUDIO_SECONDS = 0.2
DEMO_AUDIO_URL = (
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/"
    "resolve/main/fleurs_en_us_test_0346.wav"
)


@dataclass(frozen=True)
class Transcriber:
    """Loaded ASR model bundle and inference helper."""

    processor: AutoProcessor
    model: AutoModelForSpeechSeq2Seq
    device: str
    dtype: torch.dtype

    @classmethod
    def from_pretrained(cls, model_id: str, device: str, dtype: torch.dtype) -> "Transcriber":
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device)
        model.eval()
        return cls(processor=processor, model=model, device=device, dtype=dtype)

    def transcribe(
        self,
        audio_input: str | np.ndarray,
        language: str | None,
        mode: str,
    ) -> tuple[str, float]:
        """Run inference on an audio path/URL or 16 kHz mono numpy array."""
        inputs = self.processor.apply_transcription_request(
            audio=audio_input,
            language=language,
            transcript_mode=mode,
        ).to(self.device, dtype=self.dtype)

        start_time = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(**inputs)
        elapsed = time.perf_counter() - start_time

        decode_kwargs: dict = {"skip_special_tokens": True}
        if "audio_chunk_index" in inputs:
            decode_kwargs["audio_chunk_index"] = inputs["audio_chunk_index"]

        transcript = self.processor.decode(outputs, **decode_kwargs)
        if isinstance(transcript, list):
            transcript = transcript[0]
        return transcript, elapsed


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

    args = parser.parse_args()
    source_count = sum([bool(args.audio), args.demo, args.mic])
    if source_count == 0:
        parser.error("provide an audio file path/URL, --demo, or --mic.")
    if source_count > 1:
        parser.error("audio path, --demo, and --mic are mutually exclusive.")
    if args.duration is not None:
        if not args.mic:
            parser.error("--duration can only be used with --mic.")
        if args.duration < MIN_AUDIO_SECONDS:
            parser.error(f"--duration must be at least {MIN_AUDIO_SECONDS} seconds.")
    return args


def resolve_device(requested: str) -> tuple[str, torch.dtype]:
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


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
        return frames.reshape(-1)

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
    return np.concatenate(chunks, axis=0).reshape(-1)


def run_mic_loop(transcriber: Transcriber, args: argparse.Namespace) -> int:
    print("\nLive microphone mode ready.")
    try:
        while True:
            audio_np = record_from_mic(args.duration)
            if audio_np is None or audio_np.shape[0] < int(SAMPLE_RATE * MIN_AUDIO_SECONDS):
                if args.duration is not None:
                    print("Recording too short, no transcript produced.", file=sys.stderr)
                    return 1
                print("Recording too short, skipping.\n")
            else:
                print(f"Captured {audio_np.shape[0] / SAMPLE_RATE:.2f}s of audio. Transcribing...")
                transcript, elapsed = transcriber.transcribe(audio_np, args.language, args.mode)
                print(f"Done in {elapsed:.2f}s\n--- Transcript ---\n{transcript}\n")

            if args.duration is not None:
                break
    except KeyboardInterrupt:
        print("\nExiting microphone mode.")
    return 0


def main() -> int:
    args = parse_args()
    device, dtype = resolve_device(args.device)
    print(f"Loading model '{args.model}' on {device} ({dtype})...")
    start_time = time.perf_counter()
    transcriber = Transcriber.from_pretrained(args.model, device, dtype)
    print(f"Model loaded in {time.perf_counter() - start_time:.2f}s")

    if args.mic:
        return run_mic_loop(transcriber, args)

    audio_source = DEMO_AUDIO_URL if args.demo else args.audio
    print(f"Transcribing: {audio_source}")
    transcript, elapsed = transcriber.transcribe(audio_source, args.language, args.mode)
    print(f"Done in {elapsed:.2f}s\n")
    print("--- Transcript ---")
    print(transcript)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
