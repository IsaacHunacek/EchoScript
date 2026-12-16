"""
Audiobook projects: generate every chunk with Breeze TTS, regenerate single
chunks, and export everything as one .m4a with chapter markers + metadata.

Layout on disk:
    backend/projects/<id>/project.json
    backend/projects/<id>/audio/0007.wav
    backend/projects/<id>/<title>.m4a          (after export)
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import wave
import zlib
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import httpx
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from audio_fx import bandwidth, process_clip, render_clip, speech_seconds
from ml_chunker import DurationEstimator, assign_delivery, assign_pauses

PAUSE_MODEL = 2      # bump when the pause rules change; old projects are re-timed on load
DELIVERY_MODEL = 2   # bump when the emotion/delivery rules change; old projects are re-analysed on load

BACKEND = Path(__file__).resolve().parent
PROJECTS = BACKEND / "projects"
VOICES_FILE = BACKEND / "voices.json"
BREEZE_URL = os.environ.get("BREEZE_URL", "http://127.0.0.1:7860").rstrip("/")
SAMPLE_RATE = 24000

router = APIRouter(prefix="/api/projects")

# =============================================================================
# Text preparation (chunker output -> Breeze request)
# =============================================================================

# Breeze speaks these as vocal events when written in parentheses inside the text
VOCAL_EVENTS = {"laugh": "(laugh)", "sigh": "(sigh)", "gasp": "(gasp)",
                "clears throat": "(clears throat)", "cough": "(cough)"}
# everything else is a delivery direction -> appended to the voice instruction
DIRECTIONS = {
    "whisper": "whispering", "murmur": "murmuring under their breath", "mumble": "mumbling",
    "shout": "shouting", "quiet": "speaking quietly", "loud": "speaking loudly",
    "fast": "speaking quickly", "slow": "speaking slowly", "sarcastic": "with a sarcastic tone",
    "excited": "sounding excited", "crying": "crying, voice breaking", "smirk": "with a wry, amused tone",
    "angry": "sounding angry", "sad": "sounding sad", "happy": "sounding happy",
    "fearful": "sounding afraid", "surprised": "sounding surprised", "disgusted": "sounding disgusted",
}
LEAD_TAGS = re.compile(r"^\s*((?:\[[^\]]+\]\s*)+)")
SILENT_TYPES = {"scene_break"}


def prepare(text: str, chunk_type: str, description: str,
            delivery: Optional[str] = None) -> tuple[str, Optional[str]]:
    """Return (tts_text, instruction). With `delivery` (from the context analysis, already
    including tag cues) the bracket tags only supply vocal events like (sigh)."""
    events, directions = [], []
    m = LEAD_TAGS.match(text)
    if m:
        for tag in re.findall(r"\[([^\]]+)\]", m.group(1)):
            t = tag.strip().lower()
            if t in VOCAL_EVENTS:
                events.append(VOCAL_EVENTS[t])
            elif t in DIRECTIONS:
                directions.append(DIRECTIONS[t])
        text = text[m.end():]
    if chunk_type in ("dialogue", "internal_monologue"):
        text = text.replace('"', "")
    text = re.sub(r"\s*--\s*", " — ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if events:
        text = " ".join(events) + " " + text

    instruction = description.strip()
    if delivery is not None:
        return text, f"{instruction} {delivery}".strip() or None
    if chunk_type == "internal_monologue":
        directions.append("as a quiet inner thought")
    if directions:
        d = "Delivery for this line: " + ", ".join(directions) + "."
        instruction = f"{instruction} {d}".strip()
    return text, instruction or None


def chunk_instruction(c: dict) -> tuple[str, Optional[str]]:
    """What a chunk is sent to Breeze as, in clone mode (the voice itself comes from the reference)."""
    return prepare(c["text"], c["chunk_type"], "", c.get("delivery") or "")


def read_voices() -> Dict[str, dict]:
    try:
        return json.loads(VOICES_FILE.read_text(encoding="utf-8")).get("assignments", {})
    except Exception:
        return {}


def voice_key(speaker: str, voices: Dict[str, dict], refs: Dict[str, dict]) -> str:
    """'unknown' speakers borrow the narrator's voice unless they were given their own."""
    if speaker == "unknown" and "unknown" not in refs and not voices.get("unknown", {}).get("description", "").strip():
        return "narrator"
    return speaker


def voice_settings(key: str, voices: Dict[str, dict]) -> dict:
    return {"description": "", "cfg_scale": 4.0, "seed": 42, **(voices.get(key) or {})}


# =============================================================================
# Locked voices: one reference clip per character, cloned for every chunk
# =============================================================================
#
# Voice *design* (description only) re-samples the voice on every request, so a
# character drifts from chunk to chunk. Instead we design the voice once, keep
# that clip + its exact transcript, and generate every chunk with Breeze's voice
# *clone* mode (ref_audio + ref_text). Per-line delivery cues still go in as an
# instruction, which makes it Breeze's "voice direction" mode.

REFS_DIR = BACKEND / "voice_refs"
REFS_FILE = REFS_DIR / "refs.json"
# neutral, ~10 s, varied phonemes - what a designed voice reads to become the reference
REF_TEXT = ("I have been thinking about what you said, and I believe you were right. "
            "Some things simply take time, and the best words are often worth the wait.")
CLONE_CFG = 1.0                     # Breeze's default for plain cloning
_refs_lock = threading.RLock()
PREVIEWS_DIR = REFS_DIR / "previews"     # last designed preview per character (lockable after restarts)
PREVIEWS_FILE = PREVIEWS_DIR / "previews.json"


def read_refs() -> Dict[str, dict]:
    try:
        refs = json.loads(REFS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {k: v for k, v in refs.items() if (REFS_DIR / v["id"]).exists()}


def _write_refs(refs: Dict[str, dict]) -> None:
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = REFS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(refs, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(REFS_FILE)


def ref_text_clean(text: str) -> str:
    """Text exactly as spoken: no tags, quotes or vocal events (needed as a clone transcript)."""
    t, _ = prepare(text, "dialogue", "")
    return re.sub(r"\([^)]*\)\s*", "", t).strip()


def _wav_bytes(pcm: bytes, rate: int) -> bytes:
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def save_ref(key: str, pcm: bytes, rate: int, text: str, description: str, seed: int, source: str) -> dict:
    with _refs_lock:
        refs = read_refs()
        old = refs.get(key)
        slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")[:30] or "voice"
        fid = f"{slug}-{int(time.time() * 1000)}.wav"
        REFS_DIR.mkdir(parents=True, exist_ok=True)
        clean = process_clip(pcm, rate)
        (REFS_DIR / fid).write_bytes(_wav_bytes(clean, rate))
        refs[key] = {"id": fid, "text": text, "description": description, "seed": seed, "source": source,
                     "duration": round(len(pcm) / 2 / rate, 2), "created": time.time(),
                     "bandwidth": bandwidth(clean, rate)}
        _write_refs(refs)
        if old and old["id"] != fid:
            (REFS_DIR / old["id"]).unlink(missing_ok=True)
        return refs[key]


def _name_file(name: str, ext: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30] or "voice"
    return f"{slug}-{zlib.crc32(name.encode('utf-8')):08x}.{ext}"


MAX_TAKES = 12                           # per character; the oldest unlocked take goes first
TAKES_FILE = PREVIEWS_DIR / "takes.json"


def _write_takes(idx: Dict[str, list]) -> None:
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TAKES_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(idx, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(TAKES_FILE)


def read_takes() -> Dict[str, list]:
    """Voice-design takes per character (newest first). Older single previews are moved in once."""
    with _refs_lock:
        try:
            idx = json.loads(TAKES_FILE.read_text(encoding="utf-8"))
        except Exception:
            idx = {}
        if PREVIEWS_FILE.exists():                      # migrate the old one-preview-per-character store
            try:
                for name, v in json.loads(PREVIEWS_FILE.read_text(encoding="utf-8")).items():
                    if (PREVIEWS_DIR / v["file"]).exists():
                        idx.setdefault(name, []).insert(0, {**v, "id": f"t{int(v.get('created', time.time()) * 1000)}",
                                                            "cfg_scale": 4.0})
            except Exception:
                pass
            PREVIEWS_FILE.unlink(missing_ok=True)
            _write_takes(idx)
        out = {}
        for name, takes in idx.items():
            keep = [t for t in takes if (PREVIEWS_DIR / t["file"]).exists()]
            for t in keep:
                if "bandwidth" not in t:
                    t["bandwidth"] = _wav_file_bandwidth(PREVIEWS_DIR / t["file"])
            if keep:
                out[name] = keep
        return out


def _wav_file_bandwidth(path: Path) -> Optional[dict]:
    try:
        with wave.open(str(path), "rb") as w:
            return bandwidth(w.readframes(w.getnframes()), w.getframerate())
    except Exception:
        return None


def save_take(name: str, pcm: bytes, rate: int, text: str, description: str, cfg_scale: float, seed: Optional[int],
              extra: Optional[dict] = None) -> dict:
    with _refs_lock:
        PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        tid = f"t{int(time.time() * 1000)}"
        fname = _name_file(name, "wav").replace(".wav", f"-{tid}.wav")
        (PREVIEWS_DIR / fname).write_bytes(_wav_bytes(pcm, rate))
        idx = read_takes()
        take = {"id": tid, "file": fname, "text": text, "description": description, "cfg_scale": cfg_scale,
                "seed": seed, "duration": round(len(pcm) / 2 / rate, 2), "created": time.time(),
                "bandwidth": bandwidth(pcm, rate), **(extra or {})}
        takes = [take] + idx.get(name, [])
        locked = (read_refs().get(name) or {}).get("take")
        while len(takes) > MAX_TAKES:
            drop = next((t for t in reversed(takes) if t["id"] != locked), takes[-1])
            takes.remove(drop)
            (PREVIEWS_DIR / drop["file"]).unlink(missing_ok=True)
        idx[name] = takes
        _write_takes(idx)
        return take


def drop_takes(name: str, tid: Optional[str] = None) -> None:
    with _refs_lock:
        idx = read_takes()
        gone = [t for t in idx.get(name, []) if tid is None or t["id"] == tid]
        idx[name] = [t for t in idx.get(name, []) if t not in gone]
        if not idx[name]:
            del idx[name]
        for t in gone:
            (PREVIEWS_DIR / t["file"]).unlink(missing_ok=True)
        _write_takes(idx)


def unlock(key: str) -> None:
    with _refs_lock:
        refs = read_refs()
        old = refs.pop(key, None)
        _write_refs(refs)
        if old:
            (REFS_DIR / old["id"]).unlink(missing_ok=True)


def design_seed(key: str, seed: int) -> int:
    """Per-character seed for voice design, so two characters with the same description
    (or none at all) still get different voices. Previews use it too, so they match the lock."""
    return int(seed) + zlib.crc32(key.encode("utf-8")) % 100000


def design_reference(key: str, v: dict) -> dict:
    seed = design_seed(key, v.get("seed", 42))
    form = {"text": REF_TEXT, "cfg_scale": str(CLONE_CFG), "seed": str(seed)}
    if v.get("description", "").strip():       # Breeze only accepts CFG > 1 with an instruction
        form["instruction"] = v["description"].strip()
        form["cfg_scale"] = str(v.get("cfg_scale", 4.0))
    pcm, rate = call_breeze(form)
    return save_ref(key, pcm, rate, REF_TEXT, v.get("description", ""), seed, "description")


def ensure_ref(key: str, v: dict) -> dict:
    with _refs_lock:                       # two chunks of a new speaker must not both design a voice
        ref = read_refs().get(key)
        return ref or design_reference(key, v)


def call_breeze(form: dict, ref: Optional[dict] = None) -> tuple[bytes, int]:
    """POST /v1/audio/speech; clone mode when `ref` is given. Waits while Breeze is busy (409)."""
    form = dict(form)
    files = None
    if ref:
        form["ref_text"] = ref["text"]
        files = {"ref_audio": ("ref.wav", (REFS_DIR / ref["id"]).read_bytes(), "audio/wav")}
    for _ in range(120):
        try:
            r = httpx.post(f"{BREEZE_URL}/v1/audio/speech", data=form, files=files, timeout=600)
        except httpx.ConnectError:
            raise ConnectionError(f"Breeze TTS server not reachable at {BREEZE_URL}")
        if r.status_code == 409:
            time.sleep(1.0)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"TTS error {r.status_code}: {r.text[:200]}")
        if not r.content:
            raise RuntimeError("TTS returned no audio")
        return r.content, int(r.headers.get("X-Sample-Rate", SAMPLE_RATE))
    raise RuntimeError("TTS server stayed busy")


# =============================================================================
# Project storage
# =============================================================================

_locks: Dict[str, threading.RLock] = {}
_cache: Dict[str, dict] = {}


def _lock(pid: str) -> threading.RLock:
    return _locks.setdefault(pid, threading.RLock())


def _dir(pid: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]{4,40}", pid):
        raise HTTPException(400, "bad project id")
    return PROJECTS / pid


def load(pid: str) -> dict:
    if pid in _cache:
        return _cache[pid]
    f = _dir(pid) / "project.json"
    if not f.exists():
        raise HTTPException(404, "project not found")
    p = json.loads(f.read_text(encoding="utf-8"))
    for c in p["chunks"]:                      # a crash mid-chunk leaves "generating"
        if c["status"] == "generating":
            c["status"] = "done" if _has_audio(pid, c) else "pending"
    if p.get("pause_model") != PAUSE_MODEL:    # re-time with the current pause rules (no regeneration needed)
        assign_pauses(p["chunks"])
        p["pause_model"] = PAUSE_MODEL
        save(p)
    if p.get("delivery_model") != DELIVERY_MODEL:   # work out emotions/delivery for older projects
        assign_delivery(p["chunks"], p.get("genders"))
        p["delivery_model"] = DELIVERY_MODEL
        save(p)
    _cache[pid] = p
    return p


def save(p: dict) -> None:
    d = _dir(p["id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "project.tmp"
    tmp.write_text(json.dumps(p, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(d / "project.json")


def wav_path(pid: str, idx: int) -> Path:
    return _dir(pid) / "audio" / f"{idx:05d}.wav"


def _has_audio(pid: str, c: dict) -> bool:
    """A finished clip exists for this chunk (a regeneration keeps it until the new one is ready)."""
    return c.get("rev", 0) > 0 and wav_path(pid, c["index"]).exists()


# =============================================================================
# Generation worker (Breeze runs one request at a time -> one worker thread)
# =============================================================================

class Worker:
    """One generation at a time (Breeze runs one request at a time). The queue holds (pid, idx);
    a chunk is in it at most once. Per project it keeps counts for the current run, so the UI
    can show "7 of 20" and an ETA."""

    def __init__(self):
        self.queue: deque = deque()          # (pid, idx)
        self.cv = threading.Condition()
        self.current: Optional[tuple] = None
        self.run_done: Dict[str, int] = {}
        self.run_failed: Dict[str, int] = {}
        self.run_seconds: Dict[str, float] = {}
        self.last_error: Dict[str, str] = {}
        self.tts_loading = False             # the TTS model is being loaded for a new run
        threading.Thread(target=self._loop, daemon=True).start()

    def _start_run(self) -> None:
        """A run is starting: free the LLM's memory and load the TTS model (it unloads itself when idle)."""
        try:
            import voice_llm
            voice_llm.unload()
        except Exception:
            pass
        self.tts_loading = True
        try:
            httpx.post(f"{BREEZE_URL}/v1/load", timeout=600)     # older Breeze servers: 404, loads on first request
        except httpx.HTTPError:
            pass                                                  # call_breeze reports an unreachable server
        finally:
            self.tts_loading = False

    # -- queue management --
    def enqueue(self, pid: str, idxs: List[int], front: bool = False) -> int:
        """Add chunks (skipping ones already waiting or running). front=True puts them next in line,
        moving them up if they were already waiting further back."""
        with self.cv:
            if front:
                self.queue = deque(q for q in self.queue if not (q[0] == pid and q[1] in set(idxs)))
            existing = set(self.queue)
            items = [(pid, i) for i in dict.fromkeys(idxs) if (pid, i) not in existing and self.current != (pid, i)]
            if front:
                for it in reversed(items):
                    self.queue.appendleft(it)
            else:
                self.queue.extend(items)
            if items and not self._busy(pid):
                self.run_done[pid] = self.run_failed[pid] = 0
                self.run_seconds[pid] = 0.0
            self.last_error.pop(pid, None)
            self.cv.notify()
            return len(items)

    def dequeue(self, pid: str, idxs: Optional[List[int]] = None) -> int:
        """Take chunks out of the queue (all of the project's if idxs is None). A chunk that is
        already being generated finishes."""
        with self.cv:
            drop = None if idxs is None else set(idxs)
            before = len(self.queue)
            self.queue = deque(q for q in self.queue if not (q[0] == pid and (drop is None or q[1] in drop)))
            return before - len(self.queue)

    def stop(self, pid: str) -> None:
        self.dequeue(pid)

    def _busy(self, pid: str) -> bool:
        return any(q[0] == pid for q in self.queue) or bool(self.current and self.current[0] == pid)

    def snapshot(self, pid: str) -> dict:
        with self.cv:
            waiting = [i for p, i in self.queue if p == pid]
            cur = self.current[1] if self.current and self.current[0] == pid else None
            ahead = sum(1 for p, _ in self.queue if p != pid) if waiting else 0
            return {"waiting": waiting, "current": cur, "other_projects": ahead,
                    "done": self.run_done.get(pid, 0), "failed": self.run_failed.get(pid, 0),
                    "seconds": self.run_seconds.get(pid, 0.0)}

    def queued(self, pid: str) -> List[int]:
        return self.snapshot(pid)["waiting"]

    # -- loop --
    def _loop(self):
        idle = True
        while True:
            with self.cv:
                while not self.queue:
                    self.current = None
                    idle = True
                    self.cv.wait()
                starting = idle
                idle = False
                pid, idx = self.current = self.queue.popleft()
            if starting:
                self._start_run()
            t0 = time.time()
            try:
                self._generate(pid, idx)
                ok = True
            except Exception as e:
                ok = False
                self.last_error[pid] = str(e)
                with _lock(pid):
                    p = load(pid)
                    if idx < len(p["chunks"]):
                        c = p["chunks"][idx]
                        # a failed *re*generation keeps the clip that was already there
                        c["status"] = "done" if _has_audio(pid, c) else "error"
                        c["error"] = str(e)[:300]
                        save(p)
                if isinstance(e, ConnectionError):   # server gone: don't burn through the queue
                    self.stop(pid)
            with self.cv:
                if ok:
                    self.run_done[pid] = self.run_done.get(pid, 0) + 1
                    self.run_seconds[pid] = self.run_seconds.get(pid, 0) + (time.time() - t0)
                else:
                    self.run_failed[pid] = self.run_failed.get(pid, 0) + 1
                self.current = None

    def _generate(self, pid: str, idx: int) -> None:
        with _lock(pid):
            p = load(pid)
            if idx >= len(p["chunks"]):
                return
            c = p["chunks"][idx]
            if c["chunk_type"] in SILENT_TYPES or not re.search(r"\w", c["text"]):
                c.update(status="silent", duration=0.0, error=None)
                save(p)
                return
            c["status"] = "generating"
            speaker, take = c["speaker"], int(c.get("take", 0))
            text, instruction = chunk_instruction(c)

        voices = read_voices()
        key = voice_key(speaker, voices, read_refs())
        v = voice_settings(key, voices)
        ref = ensure_ref(key, v)                       # designs + locks the voice on first use
        # with a reference the description is baked into the clip; only the line's delivery is sent
        seed = int(v.get("seed", 42)) + take
        form = {"text": text, "seed": str(seed),
                "cfg_scale": str(v.get("cfg_scale", 4.0) if instruction else CLONE_CFG)}
        if instruction:
            form["instruction"] = instruction
        pcm, rate = call_breeze(form, ref)
        pcm = process_clip(pcm, rate, normalize=False)   # trim edge noise/silence, fades; keeps the line's own level

        out = wav_path(pid, idx)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes(pcm)
        tmp.replace(out)

        with _lock(pid):
            p = load(pid)
            c = p["chunks"][idx]
            c.update(status="done", error=None, duration=round(len(pcm) / 2 / rate, 2),
                     rev=c.get("rev", 0) + 1, seed=seed, tts_text=text, instruction=instruction,
                     voice_ref=ref["id"])
            p["sample_rate"] = rate
            save(p)


worker = Worker()

# =============================================================================
# API
# =============================================================================

CHUNK_FIELDS = ("text", "speaker", "chunk_type", "expression_tags", "est_duration", "pause_after_ms",
                "paragraph", "para_start", "emotion", "delivery")
KEEP_FLAGS = ("speaker_custom", "speaker_source", "delivery_custom", "delivery_source", "review")


class NewProject(BaseModel):
    title: str = "Untitled"
    chunks: List[dict] = Field(..., min_length=1)
    characters: Optional[Dict[str, dict]] = None     # {name: {gender, ...}} from the chunker


class Meta(BaseModel):
    title: str = ""
    author: str = ""
    narrator: str = ""
    year: str = ""
    genre: str = "Audiobook"
    description: str = ""


class ExportRequest(BaseModel):
    meta: Meta
    bitrate: int = Field(96, ge=32, le=320)
    cover: Optional[str] = None          # data: URL (jpeg/png)
    allow_partial: bool = False


class Regenerate(BaseModel):
    text: Optional[str] = None
    new_take: bool = True
    delivery: Optional[str] = None      # hand-written direction ("" = none)
    delivery_auto: bool = False         # go back to the automatic direction
    speaker: Optional[str] = None       # who says it (set by hand; the re-check leaves it alone)


@router.get("")
def list_projects():
    out = []
    for d in sorted(PROJECTS.glob("*/project.json"), key=lambda f: -f.stat().st_mtime):
        try:
            p = load(d.parent.name)
            out.append({"id": p["id"], "title": p["meta"]["title"], "created": p["created"],
                        "chunks": len(p["chunks"])})
        except Exception:
            pass
    return out


STRUCT_TYPES = {"title", "chapter_heading", "scene_break", "time_jump"}


@router.get("/speakers")
def project_speakers():
    """Every speaker in any saved project, with chunk counts and a sample line (for the Voices tab)."""
    counts: Dict[str, int] = {}
    samples: Dict[str, str] = {}
    genders: Dict[str, str] = {}
    good = lambda t: t and 25 < len(t) < 220
    for d in sorted(PROJECTS.glob("*/project.json"), key=lambda f: -f.stat().st_mtime):
        try:
            p = load(d.parent.name)
        except Exception:
            continue
        for c in p["chunks"]:
            sp = c.get("speaker") or "unknown"
            if sp == "unknown" or c.get("chunk_type") in STRUCT_TYPES:
                continue
            counts[sp] = counts.get(sp, 0) + 1
            cur = samples.get(sp)
            if not cur or (good(c["text"]) and not good(cur)):
                samples[sp] = c["text"]
        for name, g in (p.get("genders") or {}).items():
            if g and g != "unknown":
                genders.setdefault(name, g)
    return {"counts": counts, "samples": samples, "genders": genders}


def _reusable_clips() -> Dict[tuple, tuple]:
    """(text, speaker) -> (project id, chunk) for every generated clip on disk, newest project wins."""
    found: Dict[tuple, tuple] = {}
    for f in sorted(PROJECTS.glob("*/project.json"), key=lambda f: f.stat().st_mtime):
        try:
            old = load(f.parent.name)
        except Exception:
            continue
        for c in old["chunks"]:
            if c["status"] == "done" and wav_path(old["id"], c["index"]).exists():
                found[(c["text"], c["speaker"])] = (old["id"], c)
    return found


def _make_chunk(pid: str, i: int, c: dict, reuse: Dict[tuple, tuple]) -> tuple[dict, bool]:
    """A project chunk from a chunker chunk; reuses an existing clip with the same words and speaker."""
    cc = {k: c.get(k) for k in CHUNK_FIELDS}
    for k in KEEP_FLAGS:                      # edits from the chunker (the AI review, the user) survive
        if c.get(k):
            cc[k] = c[k]
    cc.update(index=i, status="silent" if cc["chunk_type"] in SILENT_TYPES else "pending",
              rev=0, take=0, duration=0.0 if cc["chunk_type"] in SILENT_TYPES else None, error=None)
    hit = reuse.get((cc["text"], cc["speaker"])) if cc["status"] == "pending" else None
    if not hit:
        return cc, False
    src_pid, src = hit
    dst = wav_path(pid, i)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".copy")
    shutil.copyfile(wav_path(src_pid, src["index"]), tmp)
    tmp.replace(dst)
    for k in ("status", "duration", "seed", "take", "tts_text", "instruction", "voice_ref", "fx"):
        if k in src:
            cc[k] = src[k]
    cc["rev"] = 1
    return cc, True


@router.post("")
def create_project(req: NewProject):
    pid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    reuse = _reusable_clips()
    chunks, reused = [], 0
    for i, c in enumerate(req.chunks):
        cc, hit = _make_chunk(pid, i, c, reuse)
        chunks.append(cc)
        reused += hit
    genders = {k: (v or {}).get("gender", "unknown") for k, v in (req.characters or {}).items()}
    assign_pauses(chunks)
    assign_delivery(chunks, genders)
    p = {"id": pid, "created": time.time(), "sample_rate": SAMPLE_RATE, "chunks": chunks,
         "meta": Meta(title=req.title).model_dump(), "export": None, "pause_model": PAUSE_MODEL,
         "delivery_model": DELIVERY_MODEL, "genders": genders}
    _cache[pid] = p
    save(p)
    return {**p, "reused": reused}


# ---- appending --------------------------------------------------------------

def _chunk_key(c: dict) -> tuple:
    return (re.sub(r"\s+", " ", c.get("text") or "").strip().lower(), c.get("speaker"), c.get("chunk_type"))


REWRITE_TAIL_MAX = 3     # the last few chunks may be split/merged differently once more text follows


def plan_append(old: List[dict], new: List[dict]) -> dict:
    """How the chunker output `new` continues the project chunks `old`.

    - new starts with the whole project (the story was extended and re-chunked): add what follows
    - new starts with all but the last few project chunks (same, but the boundary was chunked
      differently now that more text follows): replace those last few, then add the rest
    - new starts with the project's last chunks (overlapping paste): add what follows the overlap
    - otherwise: it's all new text, add all of it at the end"""
    ok, nk = [_chunk_key(c) for c in old], [_chunk_key(c) for c in new]
    lcp = 0
    while lcp < min(len(ok), len(nk)) and ok[lcp] == nk[lcp]:
        lcp += 1
    if lcp == len(ok):
        return {"mode": "extend", "keep": len(ok), "skip": lcp, "replace": 0}
    if lcp == len(nk):                                     # an earlier part of the project, chunked again
        return {"mode": "contained", "keep": len(ok), "skip": len(nk), "replace": 0}
    if lcp >= max(1, len(ok) - REWRITE_TAIL_MAX) and lcp >= len(ok) // 2:
        return {"mode": "rewrite_tail", "keep": lcp, "skip": lcp, "replace": len(ok) - lcp}
    for k in range(min(len(ok), len(nk)), 1, -1):          # overlap of at least 2 chunks
        if ok[-k:] == nk[:k]:
            return {"mode": "overlap", "keep": len(ok), "skip": k, "replace": 0}
    return {"mode": "append", "keep": len(ok), "skip": 0, "replace": 0}


class AppendRequest(BaseModel):
    chunks: List[dict] = Field(..., min_length=1)
    characters: Optional[Dict[str, dict]] = None
    dry_run: bool = False


@router.post("/{pid}/append")
def append_chunks(pid: str, req: AppendRequest):
    """Add chunker output to the end of a project (see plan_append for how overlap is handled).
    Generated chunks that stay are untouched; only the pause after the old last chunk can change."""
    with _lock(pid):
        p = load(pid)
        plan = plan_append(p["chunks"], req.chunks)
        incoming = req.chunks[plan["skip"]:]
        have = {_chunk_key(c) for c in p["chunks"] if c["chunk_type"] not in SILENT_TYPES | {"chapter_heading", "title"}}
        spoken_in = [c for c in incoming if c.get("chunk_type") not in SILENT_TYPES | {"chapter_heading", "title"}]
        plan.update(add=len(incoming), total=plan["keep"] + len(incoming),
                    duplicates=sum(_chunk_key(c) in have for c in spoken_in), spoken=len(spoken_in))
        if req.dry_run:
            return plan
        if not incoming and not plan["replace"]:
            return plan
        q = worker.snapshot(pid)
        busy = set(q["waiting"]) | ({q["current"]} if q["current"] is not None else set())
        if plan["replace"] and any(i >= plan["keep"] for i in busy):
            raise HTTPException(409, "Stop generation first: the last chunks of the project would be replaced")

        old_tail = p["chunks"][plan["keep"]:]
        reuse = _reusable_clips()
        for c in old_tail:            # replaced chunks can hand their clips to identical new ones
            if _has_audio(pid, c):
                tmp = wav_path(pid, c["index"]).with_suffix(".old")
                wav_path(pid, c["index"]).replace(tmp)
                reuse[(c["text"], c["speaker"])] = (pid, {**c, "_file": tmp})
        kept = p["chunks"][:plan["keep"]]
        before = {c["index"]: (c.get("emotion"), c.get("delivery")) for c in kept}

        reused = 0
        for n, c in enumerate(incoming):
            i = plan["keep"] + n
            hit = reuse.get((c.get("text"), c.get("speaker")))
            if hit and hit[0] == pid and "_file" in hit[1]:            # from the replaced tail
                src = hit[1]
                cc, _ = _make_chunk(pid, i, c, {})
                if cc["status"] == "pending":
                    wav_path(pid, i).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src["_file"], wav_path(pid, i))
                    for k in ("status", "duration", "seed", "take", "tts_text", "instruction", "voice_ref", "fx"):
                        if k in src:
                            cc[k] = src[k]
                    cc["rev"] = 1
                    reused += 1
            else:
                cc, hit2 = _make_chunk(pid, i, c, reuse)
                reused += hit2
            kept.append(cc)
        for c in old_tail:
            tmp = wav_path(pid, c["index"]).with_suffix(".old")
            if tmp.exists():
                tmp.unlink()
        for f in (_dir(pid) / "audio").glob("*.wav"):       # clips of chunks that no longer exist
            if f.stem.isdigit() and int(f.stem) >= len(kept):
                f.unlink()
        for c in kept[plan["keep"]:]:                        # a new chunk must not inherit an old clip
            if c["status"] != "done" and wav_path(pid, c["index"]).exists():
                wav_path(pid, c["index"]).unlink()

        for k, v in (req.characters or {}).items():
            g = (v or {}).get("gender", "unknown")
            if p.setdefault("genders", {}).get(k, "unknown") == "unknown":
                p["genders"][k] = g
        p["chunks"] = kept
        assign_pauses(p["chunks"])
        assign_delivery(p["chunks"], p.get("genders"))
        for c in p["chunks"][:plan["keep"]]:              # chunks already in the project keep their delivery
            if not c.get("delivery_custom"):
                c["emotion"], c["delivery"] = before[c["index"]]
        save(p)
        plan.update(reused=reused, total=len(p["chunks"]))
    return plan


@router.get("/{pid}")
def get_project(pid: str):
    with _lock(pid):
        return load(pid)


def _stale_reason(c: dict, voices: Dict[str, dict], refs: Dict[str, dict]) -> Optional[str]:
    """Why a generated clip no longer matches what would be generated now (None if it does)."""
    if c["status"] != "done":
        return None
    ref = refs.get(voice_key(c["speaker"], voices, refs))
    if c.get("voice_ref") != (ref["id"] if ref else None):
        return "voice"
    if (c.get("instruction") or None) != chunk_instruction(c)[1]:
        return "delivery"
    return None


def _is_stale(c: dict, voices: Dict[str, dict], refs: Dict[str, dict]) -> bool:
    return _stale_reason(c, voices, refs) is not None


# =============================================================================
# Pacing: every speaker keeps a steady speaking rate; the delivery can still ask for slower/faster
# =============================================================================

PACE_TYPES = {"dialogue", "narration"}
DEFAULT_FX = 0.5             # how strongly clips are made alike (pace, compression, pauses, loudness); 1 = full
DEFAULT_SPEED = 1.1          # overall playback speed; Breeze reads at a fairly relaxed pace
SPEED_MIN, SPEED_MAX = 0.8, 1.5
EVEN_MIN, EVEN_MAX = 0.95, 1.12   # evening-out per clip: slowing down drags and stretches worst, so keep it small
TEMPO_DEADBAND = 0.03
SPEED_WORDS = [            # (factor, pattern) - each group counts once per delivery
    (0.90, r"\bslow(ly)?\b|unhurried|deliberate(ly)?|drawn[- ]out|wear(y|ily)"),
    (0.95, r"\bquiet(ly)?\b|\bsoft(ly)?\b|gentl[ey]|hushed|hesita|uncertain|subdued|somber|sombre|"
           r"\bsad\b|heavy|calm(ly)?|low energy|whisper|murmur|mumbl"),
    (1.10, r"\bquick(ly)?\b|\bfast\b|rapid(ly)?|hurried(ly)?|rushed|breathless|urgent(ly)?|frantic|panick"),
    (1.05, r"excited|lively|energetic|bright|\bsharp\b|anger|angry|shout"),
]
_SPEED_RE = [(f, re.compile(pat, re.I)) for f, pat in SPEED_WORDS]
_speech_cache: Dict[tuple, float] = {}


def delivery_speed(delivery: Optional[str]) -> float:
    """How much faster (>1) or slower (<1) than the speaker's normal rate a delivery asks for."""
    f = 1.0
    for factor, rx in _SPEED_RE:
        if delivery and rx.search(delivery):
            f *= factor
    return min(1.15, max(0.85, f))


def _syllables(text: str) -> int:
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)
    return sum(DurationEstimator.count_syllables(w) for w in DurationEstimator.WORD_RE.findall(text))


def _measured(pid: str, c: dict) -> Optional[tuple]:
    """(syllables, speech seconds) of a generated clip, or None if it shouldn't be paced."""
    if c["status"] != "done" or c["chunk_type"] not in PACE_TYPES:
        return None
    text = c.get("tts_text") or c["text"]
    if re.search(r"\((?:laugh|sigh|gasp|clears throat|cough)", text):
        return None                       # vocal events take time but have no syllables
    f = wav_path(pid, c["index"])
    try:
        key = (str(f), f.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in _speech_cache:
        with wave.open(str(f), "rb") as w:
            _speech_cache[key] = speech_seconds(w.readframes(w.getnframes()), w.getframerate())
    syl, secs = _syllables(text), _speech_cache[key]
    return (syl, secs) if syl and secs > 0.15 else None


def project_speed(p: dict) -> float:
    return float(p.get("speed") or DEFAULT_SPEED)


def pace_plan(p: dict) -> Dict[int, float]:
    """Evening-out factor per generated chunk (missing = 1.0). The final tempo is this x project_speed.

    target rate = the speaker's usual rate x what the delivery asks for. The speaker's usual rate is
    measured over all of their clips (long clips count more) and pulled towards the project average
    when there is little audio of them. Short lines can't be measured reliably (a 3-syllable line is
    mostly noise), so they are corrected less."""
    pid = p["id"]
    m = {c["index"]: _measured(pid, c) for c in p["chunks"]}
    speed = {c["index"]: delivery_speed(c.get("delivery")) for c in p["chunks"]}
    tot_syl = sum(v[0] / speed[i] for i, v in m.items() if v)
    tot_sec = sum(v[1] for v in m.values() if v)
    if not tot_sec:
        return {}
    overall = tot_syl / tot_sec
    per: Dict[str, List[float]] = {}
    for c in p["chunks"]:
        v = m[c["index"]]
        if v:
            acc = per.setdefault(c["speaker"], [0.0, 0.0])
            acc[0] += v[0] / speed[c["index"]]; acc[1] += v[1]
    PRIOR_SECONDS = 4.0
    base = {k: (syl + PRIOR_SECONDS * overall) / (sec + PRIOR_SECONDS) for k, (syl, sec) in per.items()}
    plan = {}
    for c in p["chunks"]:
        v = m[c["index"]]
        if not v:
            continue
        syl, sec = v
        raw = base[c["speaker"]] * speed[c["index"]] / (syl / sec)
        conf = syl / (syl + 10.0)
        t = 1.0 + (raw - 1.0) * conf
        t = min(EVEN_MAX, max(EVEN_MIN, t))
        if abs(t - 1.0) >= TEMPO_DEADBAND:
            plan[c["index"]] = round(t, 2)
    return plan


RENDER_VERSION = 3      # bump when render_clip changes, so cached renders are rebuilt


def chunk_fx(p: dict, idx: int) -> float:
    """Evening-out strength for a chunk: its own setting if it has one, else the project's."""
    v = p["chunks"][idx].get("fx")
    if v is None:
        v = p.get("fx", DEFAULT_FX)
    return float(v)


def chunk_pace(p: dict, plan: Dict[int, float], idx: int) -> float:
    return round(1.0 + (plan.get(idx, 1.0) - 1.0) * chunk_fx(p, idx), 2)


def chunk_tempo(p: dict, plan: Dict[int, float], idx: int) -> float:
    c = p["chunks"][idx]
    if c["chunk_type"] in SILENT_TYPES:
        return 1.0
    return round(project_speed(p) * chunk_pace(p, plan, idx), 2)


def scaled_pause_ms(p: dict, c: dict) -> int:
    """Pauses between chunks shrink with the speed too (a bit less than the speech, so it doesn't rush)."""
    return int(round((c.get("pause_after_ms") or 0) / project_speed(p) ** 0.8))


def rendered_wav(pid: str, idx: int, tempo: float, strength: float) -> Path:
    """The clip as it is played and exported (paced, compressed, normalised), cached on disk."""
    src = wav_path(pid, idx)
    key = (f"{idx:05d}-v{RENDER_VERSION}-{src.stat().st_mtime_ns}"
           f"-t{int(round(tempo * 100))}-s{int(round(strength * 100))}")
    out = src.parent / "render" / f"{key}.wav"
    if out.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    with wave.open(str(src), "rb") as w:
        rate = w.getframerate()
        pcm = render_clip(w.readframes(w.getnframes()), rate, tempo, shutil.which("ffmpeg"), strength)
    tmp = out.with_name(f"{key}.{uuid.uuid4().hex[:6]}.tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(pcm)
    tmp.replace(out)
    for old in out.parent.glob(f"{idx:05d}-*.wav"):
        if old != out:
            try:
                old.unlink()
            except OSError:
                pass
    return out


def _needs(p: dict, voices: Dict[str, dict], refs: Dict[str, dict]) -> Dict[str, List[int]]:
    """What a project still needs, by kind (chunk indices)."""
    out: Dict[str, List[int]] = {"new": [], "failed": [], "voice": [], "delivery": []}
    for c in p["chunks"]:
        if c["status"] == "pending":
            out["new"].append(c["index"])
        elif c["status"] == "error":
            out["failed"].append(c["index"])
        elif c["status"] == "done":
            why = _stale_reason(c, voices, refs)
            if why:
                out[why].append(c["index"])
    return out


@router.get("/{pid}/status")
def status(pid: str):
    voices, refs = read_voices(), read_refs()
    q = worker.snapshot(pid)
    pos = {i: n + 1 for n, i in enumerate(q["waiting"])}
    with _lock(pid):
        p = load(pid)
        plan = pace_plan(p)
        speed = project_speed(p)
        needs = _needs(p, voices, refs)
        chunks = [{"status": c["status"], "rev": c.get("rev", 0), "duration": c.get("duration"),
                   "error": c.get("error"), "stale": _stale_reason(c, voices, refs),
                   "emotion": c.get("emotion"), "delivery": c.get("delivery"),
                   "delivery_custom": bool(c.get("delivery_custom")), "text": c["text"],
                   "grade": (c.get("review") or {}).get("grade"),
                   "speaker": c["speaker"], "queued": pos.get(c["index"]),
                   "pace": chunk_pace(p, plan, c["index"]), "tempo": chunk_tempo(p, plan, c["index"]),
                   "fx": chunk_fx(p, c["index"]), "fx_custom": c.get("fx") is not None,
                   "pause_ms": scaled_pause_ms(p, c)} for c in p["chunks"]]
    remaining = len(q["waiting"]) + (q["current"] is not None)
    per = q["seconds"] / q["done"] if q["done"] else None
    return {
        "chunks": chunks,
        "speed": speed,
        "fx": float(p.get("fx", DEFAULT_FX)),
        "needs": {k: len(v) for k, v in needs.items()},
        "running": remaining > 0,
        "current": q["current"],
        "queued": len(q["waiting"]),
        "waiting_on_other_projects": q["other_projects"],
        "run": {"done": q["done"], "failed": q["failed"], "total": q["done"] + q["failed"] + remaining},
        "eta_seconds": round(per * remaining) if per else None,
        "error": worker.last_error.get(pid),
        "tts_loading": worker.tts_loading and (remaining > 0),
    }


class QueueRequest(BaseModel):
    """What to generate.
    needed   - new + failed + out of date (voice or delivery changed)
    new      - never generated          failed - generation failed
    stale    - out of date              all    - every spoken chunk again (new takes)
    chunks   - just `indices` (new takes for ones already generated)
    `speaker` limits any mode to one voice. `front` puts them before whatever is already waiting."""
    mode: str = Field("needed", pattern="^(needed|new|failed|stale|all|chunks)$")
    speaker: Optional[str] = None
    indices: Optional[List[int]] = None
    front: bool = False


@router.post("/{pid}/queue")
def add_to_queue(pid: str, req: QueueRequest):
    voices, refs = read_voices(), read_refs()
    with _lock(pid):
        p = load(pid)
        needs = _needs(p, voices, refs)
        spoken = [c["index"] for c in p["chunks"] if c["status"] != "silent"]
        pick = {
            "needed": needs["new"] + needs["failed"] + needs["voice"] + needs["delivery"],
            "new": needs["new"],
            "failed": needs["failed"],
            "stale": needs["voice"] + needs["delivery"],
            "all": spoken,
            "chunks": [i for i in (req.indices or []) if 0 <= i < len(p["chunks"]) and i in set(spoken)],
        }[req.mode]
        if req.speaker:
            pick = [i for i in pick if p["chunks"][i]["speaker"] == req.speaker]
        pick = sorted(set(pick)) if req.mode != "chunks" else list(dict.fromkeys(pick))
        for i in pick:
            c = p["chunks"][i]
            if req.mode in ("all", "chunks") and c["status"] == "done":
                c["take"] = c.get("take", 0) + 1          # asked for a new version: new seed
            if c["status"] == "error" and not _has_audio(pid, c):
                c["status"] = "pending"
            c["error"] = None
        save(p)
    added = worker.enqueue(pid, pick, front=req.front)
    return {"queued": added, "matched": len(pick)}


@router.post("/{pid}/start")
def start(pid: str, stale: bool = False):
    """Old entry point: new + failed (or only out-of-date chunks with stale=true)."""
    if stale:
        return add_to_queue(pid, QueueRequest(mode="stale"))
    r1 = add_to_queue(pid, QueueRequest(mode="new"))
    r2 = add_to_queue(pid, QueueRequest(mode="failed"))
    return {"queued": r1["queued"] + r2["queued"]}


@router.delete("/{pid}/queue")
def clear_queue(pid: str):
    return {"removed": worker.dequeue(pid)}


@router.delete("/{pid}/queue/{idx}")
def unqueue_chunk(pid: str, idx: int):
    return {"removed": worker.dequeue(pid, [idx])}


@router.post("/{pid}/stop")
def stop(pid: str):
    worker.stop(pid)
    return {"ok": True}


@router.post("/{pid}/chunks/{idx}/regenerate")
def regenerate(pid: str, idx: int, req: Regenerate):
    """Queue one chunk next in line. Its current clip stays playable until the new one is ready,
    unless the text changed (then the old clip no longer matches)."""
    with _lock(pid):
        p = load(pid)
        if not 0 <= idx < len(p["chunks"]):
            raise HTTPException(404, "no such chunk")
        c = p["chunks"][idx]
        if c["chunk_type"] in SILENT_TYPES:
            raise HTTPException(400, "this chunk is a silent pause")
        changed = False
        if req.text is not None and req.text.strip() and req.text.strip() != c["text"]:
            c["text"] = req.text.strip()
            assign_pauses(p["chunks"])            # the ending punctuation may have changed
            c["status"] = "pending"               # the old clip says something else now: drop it
            f = wav_path(pid, idx)
            if f.exists():
                f.unlink()
            changed = True
        if req.speaker and req.speaker.strip() and req.speaker.strip() != c["speaker"]:
            c["speaker"] = req.speaker.strip()
            c["speaker_custom"] = True
            changed = True
        if req.delivery_auto:
            c.pop("delivery_custom", None)
            changed = True
        elif req.delivery is not None and (req.delivery.strip() or None) != c.get("delivery"):
            c["delivery"] = req.delivery.strip() or None
            c["delivery_custom"] = True
        if changed:
            assign_delivery(p["chunks"], p.get("genders"))
        if req.new_take and c["status"] == "done":
            c["take"] = c.get("take", 0) + 1
        if c["status"] == "error" and not _has_audio(pid, c):
            c["status"] = "pending"
        c["error"] = None
        save(p)
    worker.enqueue(pid, [idx], front=True)
    return {"ok": True}


class SpeedRequest(BaseModel):
    speed: float = Field(..., ge=SPEED_MIN, le=SPEED_MAX)


@router.put("/{pid}/speed")
def put_speed(pid: str, req: SpeedRequest):
    with _lock(pid):
        p = load(pid)
        p["speed"] = round(req.speed, 2)
        save(p)
    return {"ok": True, "speed": p["speed"]}


class FxRequest(BaseModel):
    strength: Optional[float] = Field(None, ge=0.0, le=1.0)   # None on a chunk = use the project's


@router.put("/{pid}/fx")
def put_project_fx(pid: str, req: FxRequest):
    with _lock(pid):
        p = load(pid)
        p["fx"] = DEFAULT_FX if req.strength is None else round(req.strength, 2)
        save(p)
    return {"ok": True, "fx": p["fx"]}


@router.put("/{pid}/chunks/{idx}/fx")
def put_chunk_fx(pid: str, idx: int, req: FxRequest):
    with _lock(pid):
        p = load(pid)
        if not 0 <= idx < len(p["chunks"]):
            raise HTTPException(404, "no such chunk")
        c = p["chunks"][idx]
        if req.strength is None:
            c.pop("fx", None)
        else:
            c["fx"] = round(req.strength, 2)
        save(p)
    return {"ok": True}


@router.get("/{pid}/audio/{idx}.wav")
def audio(pid: str, idx: int, raw: bool = False):
    f = wav_path(pid, idx)
    if not f.exists():
        raise HTTPException(404, "not generated")
    if not raw:
        with _lock(pid):
            p = load(pid)
            tempo, strength = chunk_tempo(p, pace_plan(p), idx), chunk_fx(p, idx)
        f = rendered_wav(pid, idx, tempo, strength)
    return FileResponse(f, media_type="audio/wav", headers={"Cache-Control": "no-cache"})


@router.put("/{pid}/meta")
def put_meta(pid: str, meta: Meta):
    with _lock(pid):
        p = load(pid)
        p["meta"] = meta.model_dump()
        save(p)
    return {"ok": True}


# =============================================================================
# Export: WAVs + pauses -> AAC .m4a with chapters and tags
# =============================================================================

def _ffmeta_escape(s: str) -> str:
    return re.sub(r"([=;#\\\n])", r"\\\1", s)


def build_chapters(chunks: List[dict], starts_ms: List[int], total_ms: int, book_title: str) -> List[dict]:
    chapters = []
    for c, start in zip(chunks, starts_ms):
        if c["chunk_type"] == "chapter_heading":
            chapters.append({"title": c["text"].strip(), "start": start})
    if not chapters or chapters[0]["start"] > 0:
        # material before the first heading (title page, prologue text...) gets its own chapter
        first_title = next((c["text"].strip() for c in chunks if c["chunk_type"] == "title"), None)
        chapters.insert(0, {"title": first_title or book_title or "Opening", "start": 0})
    for i, ch in enumerate(chapters):
        ch["end"] = chapters[i + 1]["start"] if i + 1 < len(chapters) else total_ms
    return [ch for ch in chapters if ch["end"] > ch["start"]]


def _safe_name(s: str) -> str:
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", s).strip().rstrip(".")
    return s[:80] or "audiobook"


LOUDNESS_LUFS, TRUE_PEAK_DB, LOUDNESS_RANGE = -19.0, -3.0, 11.0


def _loudnorm_filter(ffmpeg: str, wav: Path, rate: int) -> Optional[str]:
    """Two-pass EBU R128 normalisation of the whole book: measure, then apply one linear gain
    (clips are already compressed and levelled, so this only sets the overall loudness)."""
    base = f"loudnorm=I={LOUDNESS_LUFS}:TP={TRUE_PEAK_DB}:LRA={LOUDNESS_RANGE}"
    r = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", str(wav), "-af", base + ":print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True)
    try:
        js = json.loads(r.stderr[r.stderr.rindex("{"): r.stderr.rindex("}") + 1])
        meas = (f":measured_I={js['input_i']}:measured_TP={js['input_tp']}:measured_LRA={js['input_lra']}"
                f":measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    except (ValueError, KeyError):
        print(f"⚠ loudness measurement failed, exporting without it: {r.stderr[-300:]}")
        return None
    return f"{base}{meas},aresample={rate}"


@router.post("/{pid}/export")
def export(pid: str, req: ExportRequest):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(500, "ffmpeg not found on PATH")
    with _lock(pid):
        p = load(pid)
        p["meta"] = req.meta.model_dump()
        save(p)
        chunks = [dict(c) for c in p["chunks"]]
        plan = pace_plan(p)
    missing = [c["index"] for c in chunks if c["status"] not in ("done", "silent")]
    if missing and not req.allow_partial:
        raise HTTPException(409, f"{len(missing)} chunks are not generated yet")

    rate = p.get("sample_rate", SAMPLE_RATE)
    work = Path(tempfile.mkdtemp(prefix="export-", dir=_dir(pid)))
    try:
        combined = work / "combined.wav"
        starts_ms: List[int] = []
        frames_total = 0
        with wave.open(str(combined), "wb") as out:
            out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate)
            for c in chunks:
                starts_ms.append(round(frames_total / rate * 1000))
                f = wav_path(pid, c["index"])
                if c["status"] == "done" and f.exists():
                    f = rendered_wav(pid, c["index"], chunk_tempo(p, plan, c["index"]), chunk_fx(p, c["index"]))
                    with wave.open(str(f), "rb") as w:
                        if w.getframerate() != rate or w.getnchannels() != 1 or w.getsampwidth() != 2:
                            raise HTTPException(500, f"chunk {c['index']} has an unexpected audio format")
                        data = w.readframes(w.getnframes())
                    out.writeframes(data)
                    frames_total += len(data) // 2
                else:
                    if c["status"] != "silent":
                        continue          # partial export: skip it, no pause either
                pause = int(rate * scaled_pause_ms(p, c) / 1000)
                out.writeframes(b"\x00\x00" * pause)
                frames_total += pause
        total_ms = round(frames_total / rate * 1000)
        if total_ms == 0:
            raise HTTPException(409, "nothing generated yet")

        m = req.meta
        chapters = build_chapters(chunks, starts_ms, total_ms, m.title)
        lines = [";FFMETADATA1"]
        tags = {"title": m.title, "album": m.title, "artist": m.author, "album_artist": m.author,
                "composer": m.narrator, "date": m.year, "genre": m.genre, "comment": m.description,
                "description": m.description}
        lines += [f"{k}={_ffmeta_escape(v)}" for k, v in tags.items() if v]
        for ch in chapters:
            lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={ch['start']}", f"END={ch['end']}",
                      f"title={_ffmeta_escape(ch['title'])}"]
        meta_file = work / "meta.txt"
        meta_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_file = _dir(pid) / f"{_safe_name(m.title)}.m4a"
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
               "-i", str(combined), "-i", str(meta_file)]
        if req.cover:
            set_cover(pid, CoverRequest(data=req.cover))
        cover = _cover_file(pid)
        if cover:
            cmd += ["-i", str(cover), "-map", "0:a", "-map", "2:v", "-c:v", "copy",
                    "-disposition:v:0", "attached_pic"]
        else:
            cmd += ["-map", "0:a"]
        loud = _loudnorm_filter(ffmpeg, combined, rate)
        if loud:
            cmd += ["-af", loud]
        cmd += ["-map_metadata", "1", "-map_chapters", "1",
                "-c:a", "aac", "-b:a", f"{req.bitrate}k", "-ac", "1",
                "-movflags", "+faststart", str(out_file)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise HTTPException(500, f"ffmpeg failed: {r.stderr.strip()[-400:]}")

        info = {"file": out_file.name, "path": str(out_file), "size": out_file.stat().st_size,
                "duration": round(total_ms / 1000, 1), "chapters": chapters,
                "skipped": len(missing) if req.allow_partial else 0, "at": time.time()}
        with _lock(pid):
            p = load(pid)
            p["export"] = info
            save(p)
        return info
    finally:
        shutil.rmtree(work, ignore_errors=True)


# =============================================================================
# Voice preview / lock API  (used by the Voices tab)
# =============================================================================

voice_router = APIRouter(prefix="/api/voices")


class PreviewRequest(BaseModel):
    name: str
    text: str = Field(..., min_length=1, max_length=600)
    description: str = ""
    cfg_scale: float = Field(4.0, gt=0, le=10)
    seed: int = 42
    use_lock: bool = True


class TakeRequest(BaseModel):
    name: str
    text: str = Field(..., min_length=1, max_length=600)
    description: str = ""
    cfg_scale: float = Field(4.0, gt=0, le=10)
    seed: int = 42


class LockRequest(BaseModel):
    name: str
    source: str = Field("description", pattern="^(description|take)$")
    take: Optional[str] = None
    description: str = ""
    cfg_scale: float = Field(4.0, gt=0, le=10)
    seed: int = 42


def _tts_http_error(e: Exception) -> HTTPException:
    if isinstance(e, ConnectionError):
        return HTTPException(503, str(e))
    return HTTPException(502, str(e))


@voice_router.get("/refs")
def get_refs():
    with _refs_lock:
        refs = read_refs()
        missing = [k for k, v in refs.items() if "bandwidth" not in v]
        if missing:
            try:
                every = json.loads(REFS_FILE.read_text(encoding="utf-8"))
            except Exception:
                every = dict(refs)
            for k in missing:
                refs[k]["bandwidth"] = every.setdefault(k, refs[k])["bandwidth"] = _wav_file_bandwidth(REFS_DIR / refs[k]["id"])
            _write_refs(every)
    return refs


def _public_take(t: dict) -> dict:
    return {k: v for k, v in t.items() if k != "file"}


@voice_router.get("/takes")
def get_takes():
    return {n: [_public_take(t) for t in ts] for n, ts in read_takes().items()}


@voice_router.post("/takes")
def make_take(req: TakeRequest):
    """Design a voice from the description (one seed) and keep it as a take the user can lock."""
    text = ref_text_clean(req.text) or req.text.strip()
    seed = design_seed(req.name, req.seed)
    form = {"text": text, "seed": str(seed), "cfg_scale": str(CLONE_CFG)}
    if req.description.strip():                # Breeze only accepts CFG > 1 with an instruction
        form["instruction"] = req.description.strip()
        form["cfg_scale"] = str(req.cfg_scale)
    try:
        pcm, rate = call_breeze(form)
    except Exception as e:
        raise _tts_http_error(e)
    return _public_take(save_take(req.name, pcm, rate, text, req.description, req.cfg_scale, req.seed))


UPLOAD_MAX_BYTES = 40 * 1024 * 1024
UPLOAD_MIN_S, UPLOAD_MAX_S = 3.0, 20.0
UPLOAD_RATE = 24000                     # Breeze's output rate; references are kept at the same rate


def _decode_audio(data: bytes, suffix: str) -> bytes:
    """Any audio file ffmpeg can read -> 24 kHz mono 16-bit PCM."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(500, "ffmpeg is not installed, so uploaded clips can't be converted.")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / ("clip" + (suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,5}", suffix or "") else ".bin"))
        src.write_bytes(data)
        r = subprocess.run([ffmpeg, "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(UPLOAD_RATE),
                            "-f", "s16le", "-acodec", "pcm_s16le", "-"], capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        raise HTTPException(400, "Couldn't read that file as audio. Try a WAV, MP3, M4A, FLAC or OGG file.")
    return r.stdout


@voice_router.post("/upload")
async def upload_take(name: str = Form(...), transcript: str = Form(...), file: UploadFile = File(...)):
    """Use a real recording as a voice: it becomes a take (graded like the others) that can be locked."""
    data = await file.read(UPLOAD_MAX_BYTES + 1)
    if len(data) > UPLOAD_MAX_BYTES:
        raise HTTPException(413, "That file is too big. Trim the clip to 8-15 seconds first.")
    text = ref_text_clean(transcript) or transcript.strip()
    if len(text.split()) < 3:
        raise HTTPException(400, "Type out exactly what is said in the clip. Breeze needs the words to clone the voice.")
    pcm = _decode_audio(data, Path(file.filename or "").suffix.lower())
    secs = len(pcm) / 2 / UPLOAD_RATE
    if secs < UPLOAD_MIN_S:
        raise HTTPException(400, f"The clip is only {secs:.1f} s. Use 8-15 seconds of clear speech.")
    if secs > UPLOAD_MAX_S:
        raise HTTPException(400, f"The clip is {secs:.0f} s. Trim it to 8-15 seconds (at most {UPLOAD_MAX_S:.0f}) "
                                 "and type only the words in that part.")
    pcm = process_clip(pcm, UPLOAD_RATE)          # trim silence, high-pass, level it like designed takes
    take = save_take(name, pcm, UPLOAD_RATE, text, "", CLONE_CFG, None,
                     {"source": "upload", "filename": (file.filename or "clip")[:80]})
    return _public_take(take)


@voice_router.get("/take.wav")
def take_audio(name: str, id: str):
    t = next((t for t in read_takes().get(name, []) if t["id"] == id), None)
    if not t:
        raise HTTPException(404, "no such take")
    return FileResponse(PREVIEWS_DIR / t["file"], media_type="audio/wav", headers={"Cache-Control": "max-age=86400"})


@voice_router.delete("/takes")
def delete_takes(name: str, id: Optional[str] = None):
    drop_takes(name, id)
    return {"ok": True}


@voice_router.post("/preview")
def preview(req: PreviewRequest):
    """Read a line in the locked voice (clone), or - with no lock - straight from the description."""
    from fastapi.responses import Response
    text = ref_text_clean(req.text) or req.text.strip()
    ref = read_refs().get(req.name) if req.use_lock else None
    seed = req.seed if ref else design_seed(req.name, req.seed)
    form = {"text": text, "seed": str(seed)}
    if ref:
        form["cfg_scale"] = str(CLONE_CFG)
    else:
        form["cfg_scale"] = str(CLONE_CFG)
        if req.description.strip():
            form["instruction"] = req.description.strip()
            form["cfg_scale"] = str(req.cfg_scale)
    try:
        pcm, rate = call_breeze(form, ref)
    except Exception as e:
        raise _tts_http_error(e)
    bw = bandwidth(pcm, rate) or {}
    return Response(_wav_bytes(pcm, rate), media_type="audio/wav",
                    headers={"X-Preview-Mode": "clone" if ref else "design",
                             "X-Duration": str(round(len(pcm) / 2 / rate, 2)),
                             "X-Bandwidth-kHz": str(bw.get("khz", "")),
                             "X-Bandwidth-Max": str(bw.get("max_khz", "")),
                             "X-Bandwidth-Grade": bw.get("grade", "")})


@voice_router.post("/lock")
def lock(req: LockRequest):
    try:
        if req.source == "take":
            t = next((t for t in read_takes().get(req.name, []) if t["id"] == req.take), None)
            if not t:
                raise HTTPException(404, "That take is gone - make a new one.")
            with wave.open(str(PREVIEWS_DIR / t["file"]), "rb") as w:
                pcm, rate = w.readframes(w.getnframes()), w.getframerate()
            upload = t.get("source") == "upload"
            ref = save_ref(req.name, pcm, rate, t["text"], t["description"],
                           0 if upload else design_seed(req.name, t["seed"]), "upload" if upload else "take")
            with _refs_lock:
                refs = read_refs()
                refs[req.name]["take"] = t["id"]
                _write_refs(refs)
                ref = refs[req.name]
        else:
            with _refs_lock:
                ref = design_reference(req.name, {"description": req.description,
                                                  "cfg_scale": req.cfg_scale, "seed": req.seed})
    except HTTPException:
        raise
    except Exception as e:
        raise _tts_http_error(e)
    return ref


@voice_router.delete("/lock")
def delete_lock(name: str):
    unlock(name)
    return {"ok": True}


@voice_router.get("/ref.wav")
def ref_audio(name: str):
    ref = read_refs().get(name)
    if not ref:
        raise HTTPException(404, "no locked voice")
    return FileResponse(REFS_DIR / ref["id"], media_type="audio/wav", headers={"Cache-Control": "no-cache"})


class CoverRequest(BaseModel):
    data: str            # data: URL (jpeg/png)


def _cover_file(pid: str) -> Optional[Path]:
    for name in ("cover.jpg", "cover.png"):
        f = _dir(pid) / name
        if f.exists():
            return f
    return None


@router.put("/{pid}/cover")
def set_cover(pid: str, req: CoverRequest):
    mt = re.match(r"data:image/(jpeg|jpg|png);base64,(.+)", req.data, re.S)
    if not mt:
        raise HTTPException(400, "cover must be a JPEG or PNG")
    load(pid)
    for old in ("cover.jpg", "cover.png"):
        (_dir(pid) / old).unlink(missing_ok=True)
    f = _dir(pid) / ("cover.png" if mt.group(1) == "png" else "cover.jpg")
    f.write_bytes(base64.b64decode(mt.group(2)))
    with _lock(pid):
        p = load(pid)
        p["cover"] = f.name
        save(p)
    return {"ok": True, "cover": f.name}


@router.get("/{pid}/cover")
def get_cover(pid: str):
    f = _cover_file(pid)
    if not f:
        raise HTTPException(404, "no cover")
    return FileResponse(f, headers={"Cache-Control": "no-cache"})


@router.delete("/{pid}/cover")
def delete_cover(pid: str):
    for old in ("cover.jpg", "cover.png"):
        (_dir(pid) / old).unlink(missing_ok=True)
    with _lock(pid):
        p = load(pid)
        p["cover"] = None
        save(p)
    return {"ok": True}


@router.get("/{pid}/download")
def download(pid: str):
    p = load(pid)
    if not p.get("export"):
        raise HTTPException(404, "not exported yet")
    f = _dir(pid) / p["export"]["file"]
    if not f.exists():
        raise HTTPException(404, "export file missing")
    return FileResponse(f, media_type="audio/mp4", filename=f.name)
