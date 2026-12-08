# Cohere Transcribe 2 — Local ASR Demo

Local Speech-to-Text (ASR) CLI demo for **[Cohere Transcribe 2](https://cohere.com/blog/transcribe-2)** (`CohereLabs/cohere-transcribe-2.0-nano` and `CohereLabs/cohere-transcribe-2.0`) using Hugging Face `transformers`.

## Features

- Runs **100% locally** (CPU or CUDA GPU) using open-weight Apache 2.0 models
- **Live microphone mode** (`--mic`) — press Enter to start/stop speaking, or use `--duration` for timed capture
- Defaults to **Cohere Transcribe 2 Nano (450M)** for fast local/CPU inference, with `--model` flag to switch to the **2B** model
- Supports automatic language detection or explicit language codes (`--language`)
- Supports `clean` and `verbatim` transcript modes (`--mode`)

## Setup

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Usage

Live microphone transcription (press Enter to start/stop):

```bash
python transcribe.py --mic
```

Fixed-duration microphone capture (e.g., 5 seconds):

```bash
python transcribe.py --mic --duration 5
```

Run with the built-in sample audio:

```bash
python transcribe.py --demo
```

Transcribe a local audio file (`.wav`, `.flac`, `.ogg`, etc.):

```bash
python transcribe.py path/to/audio.wav
```

Specify language, mode, or use the larger 2B model:

```bash
python transcribe.py path/to/audio.wav --language en --mode verbatim
python transcribe.py path/to/audio.wav --model CohereLabs/cohere-transcribe-2.0
```
