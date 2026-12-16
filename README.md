<p align="center">
  <img src="docs/images/banner.png" alt="EchoScript" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/TTS-Breeze%202-1f6f86?style=flat-square" alt="Breeze TTS 2">
  <img src="https://img.shields.io/badge/LLM-Ollama-333333?style=flat-square" alt="Ollama">
  <img src="https://img.shields.io/badge/runs-locally-2e7d5b?style=flat-square" alt="Runs locally">
  <img src="https://img.shields.io/badge/license-view%20only-555555?style=flat-square" alt="License: view only">
</p>

EchoScript turns a written story into a finished audiobook. It splits the text into
speakable chunks, works out who is talking, gives every character their own voice, and
renders the whole book with a local text-to-speech model before exporting a single M4A
file with chapter markers. Nothing leaves your machine: speech comes from Breeze TTS 2
and the language-model help comes from Ollama, both running locally.

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running EchoScript](#running-echoscript)
- [Getting full-range voices](#getting-full-range-voices)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [License](#license)

## Features

**Chunker**
- Duration-aware chunking: every chunk is sized by its estimated spoken length (20 s by
  default, with a safety margin) rather than a raw character count.
- Sentence- and clause-aware splitting that is safe around abbreviations, with balanced
  chunk lengths and no one-word orphans.
- Speaker attribution for dialogue: speech tags, action beats, split and multi-paragraph
  quotes, pronoun resolution and turn-taking.
- Optional AI review with a local LLM (`qwen3:8b`) that re-checks speakers, emotions and
  delivery notes a few chunks at a time, with surrounding context.
- Per-chunk pause lengths, paragraph tracking and structure types (chapter headings,
  scene breaks, narration, dialogue), exportable as JSON.

**Voices**
- One voice per character, designed from a short text description or cloned from a clip.
- Takes-based workflow: generate several takes, compare them side by side and lock the
  one you like as the character's reference voice.
- Upload a recording (3 to 20 seconds with its transcript) to use as a voice.
- Automatic bandwidth grading of every take and reference (Full range, Muffled,
  Phone-like), so low-fidelity voices are caught before a whole book is cloned from them.
- Voice descriptions drafted from the story by a small local LLM (`qwen3:1.7b`), plus
  a library of premade voices and your own presets.

**Generate**
- Renders every chunk with Breeze TTS, with live progress, queueing and per-chunk
  regeneration, editing and playback.
- Flags chunks made with an outdated voice so they can be regenerated in one pass.
- Global reading speed (pitch preserved) and an "evening" control that evens out pace,
  compression, pauses and loudness across lines, adjustable per chunk.
- Exports one loudness-normalised M4A with chapter markers, cover art and metadata
  (title, author, narrator, year, genre, description).

## Screenshots

<p align="center">
  <img src="docs/images/chunker.png" alt="Chunker tab" width="100%">
  <br><sub><b>Chunker</b> &mdash; the story on the left, timed and attributed chunks on the right.</sub>
</p>

<p align="center">
  <img src="docs/images/voices.png" alt="Voices tab" width="100%">
  <br><sub><b>Voices</b> &mdash; describe a voice, make takes, check their bandwidth grade and lock one in.</sub>
</p>

<p align="center">
  <img src="docs/images/generate.png" alt="Generate tab" width="100%">
  <br><sub><b>Generate</b> &mdash; render, review and fine-tune every chunk, then save the book as M4A.</sub>
</p>

## How it works

```
 story.txt
    |
    v
 Chunker  (backend/ml_chunker.py)
    |  duration-sized chunks, speakers, emotions, pauses
    v
 AI review  (backend/chunk_review.py  ->  Ollama, qwen3:8b)      optional
    |
    v
 Voices  (backend/audiobook.py, voice_llm.py  ->  Breeze TTS, Ollama qwen3:1.7b)
    |  one locked reference clip per character
    v
 Generate  (backend/audiobook.py  ->  Breeze TTS)
    |  one WAV per chunk, speed and evening applied
    v
 Export  (ffmpeg)
       single M4A with chapters, cover and metadata
```

The web app is a single FastAPI server (`backend/server.py`) that serves the frontend
(`frontend/index.html`) and the API. Breeze TTS runs as a separate local server; it loads
the model on the first request and unloads it after a period of inactivity so the GPU is
free for the review model.

## Requirements

| Component | Notes |
| --- | --- |
| Python 3.11 | A virtual environment in `.venv` is recommended. |
| NVIDIA GPU with CUDA | Needed for Breeze TTS at a usable speed (PyTorch 2.9, CUDA 12.8 builds). |
| [ffmpeg](https://ffmpeg.org/) | Must be on `PATH`; used for clip decoding, tempo and the M4A export. |
| [Ollama](https://ollama.com/) | Optional. Powers AI review and voice descriptions. |

## Installation

```powershell
git clone https://github.com/IsaacHunacek/EchoScript.git
cd EchoScript

python -m venv .venv
.venv\Scripts\activate

pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .\breeze-tts
```

Installing the CUDA build of PyTorch first keeps `pip` from pulling the CPU-only build
when it installs Breeze TTS.

The Breeze TTS 2 model (`BreezeBlue/breeze-tts-2`) is downloaded from Hugging Face the
first time the TTS server starts.

For the optional AI features, install Ollama and pull the two models:

```powershell
ollama pull qwen3:8b
ollama pull qwen3:1.7b
```

## Running EchoScript

Start the TTS server in one terminal:

```powershell
cd breeze-tts
python -m breeze_infer.api BreezeBlue/breeze-tts-2 --port 7860
```

Start the app in another:

```powershell
python backend/server.py
```

Then open <http://127.0.0.1:8000>.

A typical session:

1. **Chunker** &mdash; paste a story or open a `.txt` file, choose the maximum chunk
   length and select **Chunk text**. Run the AI review if Ollama is available.
2. **Voices** &mdash; pick each character, make a few takes (or upload a clip) and select
   **Use this voice** on the best one.
3. **Generate** &mdash; create a project from the current chunks, generate all chunks,
   listen through and regenerate anything that needs it.
4. Add a cover and metadata, then select **Save as M4A**.

## Getting full-range voices

Every take and reference clip is graded by how high its audio reaches:

| Grade | Upper frequency | Meaning |
| --- | --- | --- |
| Full range | 10.5 kHz and above | Crisp, natural speech. |
| Muffled | 7 to 10.5 kHz | Noticeably dull; every cloned line inherits it. |
| Phone-like | below 7 kHz | Narrow, telephone-quality audio. |

Cloned lines copy the bandwidth of their reference, so the reference clip matters most.
In practice:

- Takes made from a text description almost always come out muffled, regardless of the
  wording. Words such as "studio" or "HD" do not help.
- Takes made with an empty description are usually full range, but the voice itself is
  random. Make several and keep the best.
- Uploading a clean recording is the most reliable route: a full-range recording stays
  full range when cloned.

## Configuration

All settings are optional environment variables.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | Port for the EchoScript web app. |
| `BREEZE_URL` | `http://127.0.0.1:7860` | Address of the Breeze TTS server. |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Address of the Ollama server. |
| `REVIEW_LLM_MODEL` | `qwen3:8b` | Model used for the AI chunk review. |
| `VOICE_LLM_MODEL` | `qwen3:1.7b` | Model used to write voice descriptions. |
| `VOICE_LLM_GPU` | `0` | Set to `1` to run the voice-description model on the GPU. |

## Project layout

```
EchoScript/
├── backend/
│   ├── server.py          FastAPI app: serves the frontend and the API
│   ├── ml_chunker.py      Duration-aware chunking and speaker attribution
│   ├── chunk_review.py    AI review of speakers and emotions (Ollama)
│   ├── voice_llm.py       Voice descriptions written from the story (Ollama)
│   ├── audiobook.py       Voices, takes, generation, effects and M4A export
│   ├── audio_fx.py        Audio processing and bandwidth grading
│   ├── voice_refs/        Locked reference clips per character
│   └── projects/          Audiobook projects: chunks, audio and exports
├── frontend/
│   ├── index.html         Single-page web app
│   └── assets/            Logo, icons and background
├── breeze-tts/            Breeze TTS 2 inference server (Apache 2.0), with local changes
├── docs/images/           README images
└── requirements.txt
```

## License

EchoScript is source-available for viewing only. You may read the code, but using,
copying, modifying or redistributing it requires written permission from the copyright
holder. See [LICENSE](LICENSE) for the full terms.

The bundled `breeze-tts` directory is the exception: it remains under the
[Apache License 2.0](breeze-tts/LICENSE), which permits use, modification and
redistribution under its terms. The changes made to it for EchoScript are listed in
[breeze-tts/MODIFICATIONS.md](breeze-tts/MODIFICATIONS.md).
