---
name: echoscript
description: Working on EchoScript, the local audiobook app in D:\EchoScript (chunker, voices, generation, M4A export with Breeze TTS 2 and Ollama). Use at the start of any task that touches this app - running or testing it, changing backend/server.py, audiobook.py, audio_fx.py, ml_chunker.py, chunk_review.py, voice_llm.py or frontend/index.html, voice quality and bandwidth questions, Breeze TTS, or the GitHub repo.
---

# EchoScript

A local web app that turns a story into a full-cast audiobook. Three tabs: **Chunker**
(split text into duration-sized chunks with speakers and emotions), **Voices** (one
locked reference clip per character), **Generate** (render every chunk with Breeze TTS,
then export one M4A with chapters). Everything runs locally. Read `README.md` for the
user-facing overview; this file is the working knowledge that is not in the code.

## House rules (from the user)

- **No Claude attribution anywhere.** No `Co-Authored-By: Claude` trailer, no
  "Generated with Claude Code" line, in commits or PRs.
- **Don't touch the user's real data or real Breeze during tests.** Test on a copy
  (see "Testing safely") on ports 8002 / 7862.
- **Ask before downloading any model** (Hugging Face, Ollama, Whisper, spaCy...).
- **Commit and push only when asked.** The repo is public, see below.
- No emojis in docs or UI copy the user will read.
- Keep the user's email out of everything.

## Layout

```
backend/server.py        FastAPI app, serves frontend + /api (chunk, workspace, voices settings, tts status)
backend/audiobook.py     projects, generation queue, voices: refs, takes, upload, preview, lock; export
backend/audio_fx.py      process_clip, render_clip (speed/evening), bandwidth() grading
backend/ml_chunker.py    duration-aware chunker + speaker attribution (spaCy optional, not installed)
backend/chunk_review.py  AI review of speakers/emotions via Ollama qwen3:8b
backend/voice_llm.py     voice descriptions via Ollama qwen3:1.7b (CPU by default)
backend/voices.json      {assignments, custom_presets}
backend/workspace.json   chunker tab state {text, fname, settings, result, updated}
backend/voice_refs/      refs.json + locked <name>-<ts>.wav clips; previews/takes.json + take wavs
backend/projects/<id>/   project.json, audio/NNNN.wav, exported .m4a
frontend/index.html      the whole UI: vanilla JS + CSS in one file (~130 KB)
breeze-tts/              Breeze TTS 2 (Apache 2.0) with local changes; has its own nested .git
```

## Running it

- App: launch config **`chunker`** in `.claude/launch.json` (`python backend/server.py`,
  port 8000). Use `preview_start {name: "chunker"}`, not Bash. It runs on the **system
  Python 3.11** (WindowsApps), not `.venv`.
- Breeze TTS (uses `.venv`), run in the background:
  `cd /d/EchoScript/breeze-tts && ../.venv/Scripts/python.exe -m breeze_infer.api BreezeBlue/breeze-tts-2 --port 7860`
  It loads the model on the first request (about 5 s) and unloads after 120 s idle.
  `GET /health` returns `{status, loaded, loading, idle_unload}`.
- Ollama runs as the user's own tray app on 11434; leave it alone.
- ffmpeg is on PATH from the user's Downloads folder.
- When the user says "shut down all servers": stop the preview server and the Breeze
  background task, then confirm ports 8000/8002/7860/7862 are free.

## Testing safely

Copy the app to the scratchpad and point it at a separate Breeze:

```bash
# Breeze test instance
cd /d/EchoScript/breeze-tts && ../.venv/Scripts/python.exe -m breeze_infer.api BreezeBlue/breeze-tts-2 --port 7862
# app copy (from <scratchpad>/app/backend)
BREEZE_URL=http://127.0.0.1:7862 python -m uvicorn server:app --port 8002
```

Back up any data file before changing it (`refs.json`, `takes.json`, `voices.json`,
`project.json`) and keep backups in the scratchpad.

## Breeze TTS facts that matter

- 24 kHz mono output; `POST /v1/audio/speech` form fields: `text`, `instruction`,
  `cfg_scale`, `seed`, optional `ref_audio` file + `ref_text`.
- `cfg_scale > 1` with **no instruction** fails: "Template 'tts_plain' does not define a
  negative prompt". The app sends `CLONE_CFG = 1.0` whenever the description is empty.
- Pace is about 2.6 to 4.5 words per second; estimate script length as a word range.
- **Cloned audio copies the reference's bandwidth.** A muffled reference makes every
  line muffled.
- **Voice design with a description almost always gives about 8 kHz (muffled) audio.**
  Measured: 0 of about 60 described takes reached full range, including "studio/HD"
  wording and lower CFG. Empty description: about 7 of 9 takes were full range, but the
  voice is random. Uploading a clean recording stays full range when cloned.

## Bandwidth grading

`audio_fx.bandwidth(pcm, rate)` returns `{khz, max_khz, grade}`: the average spectrum
of the louder half of frames (n=2048, hop 512), smoothed about 150 Hz, highest frequency
within 50 dB of the 200 to 4000 Hz peak. Grades: **full** at 10.5 kHz and above
(shown "Full range"), **limited** at 7 kHz and above ("Muffled"), else **narrow**
("Phone-like"). Stored on refs and takes; the preview endpoint returns
`X-Bandwidth-kHz / Max / Grade` headers.

## Voices model

- Each character has up to `MAX_TAKES = 12` takes in `voice_refs/previews/takes.json`
  (newest first; the oldest unlocked take is dropped). Uploads are stored as takes with
  `extra.source = "upload"`.
- "Use this voice" locks a take: `POST /api/voices/lock {name, source: "take", take}`
  copies it to a reference in `refs.json` (`source` is `take` or `upload`).
  `DELETE /lock` unlocks **and deletes the reference clip**, so back it up first.
- Upload rules: 40 MB max, 3 to 20 s after decoding (ffmpeg to 24 kHz mono), transcript
  of at least 3 words. There is no local Whisper model, so no auto-transcription.
- Narrator is locked to a full-range clip (seed 2, cfg 1, no description, `REF_TEXT`).
  As of 2026-12-15 Marcus, Elena Reyes, Senator and Official are still locked to
  muffled (about 8.3 kHz) clips, and the narrator's project clips were made with an
  older voice (shown as "old voice" in Generate).

## Frontend notes

- Tabs are `data-tab="chunker|voices|generate"` buttons; `$()` is `getElementById`.
- Voices tab code sits between `allPresets/voiceOf` and `$('addChar').onsubmit`:
  `renderEditor`, `renderTakes`, `makeTakes`, `useTake`, `setupUpload`, `hearLine`,
  `bwBadge`, shared player `vAudio`.
- The Generate tab warns about speakers whose locked voice is not full range
  (`renderVoiceWarning`).
- After editing, reload the preview and check the console; there is no build step.

## GitHub repo

- `https://github.com/IsaacHunacek/EchoScript`, branch `main`, **public**.
- Everything committed is public, including `backend/voice_refs/` and
  `backend/projects/` (story text and audio). Check what is staged before pushing.
- License: view-only `LICENSE` for EchoScript; `breeze-tts/` stays Apache 2.0. Changes
  to Breeze files must keep the "Modified for EchoScript" header comment and be listed
  in `breeze-tts/MODIFICATIONS.md`.
- `breeze-tts/` has its own nested `.git` (upstream breezeblue-ai/breeze-tts), but its
  files are tracked as ordinary files in the parent repo. Never `git add` it as a
  submodule.
- `gh` is not installed; repo settings are changed in the browser pane, pushes go
  through Git Credential Manager.
- README screenshots in `docs/images/` were taken with headless Chrome through a
  temporary `frontend/assets/_shot.html` that loads `/` in an iframe and clicks a tab.
  Delete the helper afterwards; hide local file paths in screenshots.
