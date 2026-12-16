#!/usr/bin/env python3
"""
Minimal web API + static frontend for ml_chunker.

    python backend/server.py            # http://127.0.0.1:8000

POST /api/chunk  {text, max_seconds, margin, max_chars, sps, emotion, tags,
                  semantic, merge, characters}  ->  {chunks, summary, characters}
"""

from __future__ import annotations

import os
import re
import statistics
import sys
import threading
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import json
from typing import Any, Dict, Optional

# the chunker prints unicode (✓, ⚠) - don't let a cp1252 console crash a request
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ml_chunker as mc  # noqa: E402
from fastapi import Body, FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

import audiobook  # noqa: E402

app = FastAPI(title="EchoScript chunker")
app.include_router(audiobook.router)
app.include_router(audiobook.voice_router)
import chunk_review  # noqa: E402
app.include_router(chunk_review.router)
app.include_router(chunk_review.chunk_router)
_lock = threading.Lock()          # models are not thread-safe; one job at a time
_cache: Dict[str, object] = {}    # heavy models, loaded once


class ChunkRequest(BaseModel):
    text: str = Field(..., min_length=1)
    max_seconds: float = Field(20.0, gt=0)
    margin: float = Field(0.90, gt=0, le=1)
    max_chars: Optional[int] = Field(None, gt=0)
    sps: float = Field(3.8, gt=0)
    emotion: bool = False
    tags: bool = True
    semantic: bool = True
    merge: bool = True
    characters: Optional[Dict[str, dict]] = None


def _processor(known) -> mc.SpacyProcessor:
    """Fresh character registry per request, but reuse the loaded spaCy pipeline."""
    proto = _cache.get("spacy")
    if proto is None:
        proto = _cache["spacy"] = mc.SpacyProcessor(known_characters=None)
    p = mc.SpacyProcessor.__new__(mc.SpacyProcessor)
    mc.CharacterRegistry.__init__(p, known)
    p.nlp, p.has_coref, p.gender_detector, p.doc = proto.nlp, proto.has_coref, proto.gender_detector, None
    return p


def _build_chunker(req: ChunkRequest) -> mc.MLChunker:
    known = req.characters if req.characters is not None else mc.DEFAULT_KNOWN_CHARACTERS
    ch = mc.MLChunker(
        use_emotion=req.emotion, max_seconds=req.max_seconds, use_semantic=req.semantic,
        safety_margin=req.margin, max_chars=req.max_chars, syllables_per_second=req.sps,
        use_expression_tags=req.tags, merge_narration=req.merge, known_characters=known,
    )
    ch.spacy_processor = _processor(known)
    if req.semantic:
        if "semantic" not in _cache:
            _cache["semantic"] = ch.semantic_splitter._get_model()
        ch.semantic_splitter.model = _cache["semantic"]
        ch.semantic_splitter._load_failed = _cache["semantic"] is None
    if req.emotion:
        if "emotion" not in _cache:
            try:
                _cache["emotion"] = mc.EmotionDetector()
            except Exception as e:  # missing transformers / download failure
                print(f"⚠ Emotion detector failed: {e}")
                _cache["emotion"] = None
        ch.emotion = _cache["emotion"]
        ch.use_emotion = ch.emotion is not None
    return ch


def _summary(chunks, max_seconds: float) -> dict:
    if not chunks:
        return {"count": 0}
    durs = [c.est_duration for c in chunks]
    per_speaker: Dict[str, float] = defaultdict(float)
    for c in chunks:
        per_speaker[c.speaker] += c.est_duration
    dialogue = [c for c in chunks if c.chunk_type == "dialogue"]
    return {
        "count": len(chunks),
        "spoken": sum(c.chunk_type not in mc.STRUCTURAL_TYPES for c in chunks),
        "total_seconds": round(sum(durs), 1),
        "avg_seconds": round(statistics.mean(durs), 1),
        "median_seconds": round(statistics.median(durs), 1),
        "max_seconds": round(max(durs), 1),
        "over_limit": sum(d > max_seconds for d in durs),
        "dialogue": len(dialogue),
        "unknown_speaker": sum(c.speaker == "unknown" for c in dialogue),
        "per_speaker": dict(sorted(((k, round(v, 1)) for k, v in per_speaker.items()), key=lambda x: -x[1])),
    }


@app.post("/api/chunk")
def chunk(req: ChunkRequest):
    with _lock:
        try:
            ch = _build_chunker(req)
            chunks = ch.chunk_text(req.text)
        except ImportError as e:
            raise HTTPException(500, str(e))
        chars = {k: {"gender": v.get("gender"), "mentions": v.get("mentions", 0)}
                 for k, v in (ch.characters or {}).items()}
    return {
        "chunks": [asdict(c) for c in chunks],
        "summary": _summary(chunks, req.max_seconds),
        "characters": chars,
        "semantic_active": bool(req.semantic and _cache.get("semantic") is not None),
        "emotion_active": bool(req.emotion and _cache.get("emotion") is not None),
    }


# =============================================================================
# Re-check a project's speakers and emotions with the current chunker
# =============================================================================

def _rebuild_text(chunks: list) -> str:
    """The story text, paragraph by paragraph, from a project's chunks (merged narration is
    rejoined with spaces, so a merged run of narration becomes one paragraph)."""
    paras: list = []
    prev_par, prev_struct = None, True
    for c in chunks:
        struct = c["chunk_type"] in mc.STRUCTURAL_TYPES
        start = c.get("para_start")
        start = c.get("paragraph") if start is None or start < 0 else start
        if not paras or struct or prev_struct or start != prev_par:
            paras.append(c["text"].strip())
        else:
            paras[-1] += " " + c["text"].strip()
        prev_par, prev_struct = c.get("paragraph"), struct
    return "\n\n".join(paras)


class ReanalyseRequest(BaseModel):
    dry_run: bool = False


@app.post("/api/projects/{pid}/reanalyse")
def reanalyse(pid: str, req: ReanalyseRequest):
    """Run the chunker again over the project's text and take over its speakers (for dialogue)
    and emotions/deliveries. Audio is not touched: changed chunks show up as out of date."""
    import copy
    import difflib
    with audiobook._lock(pid):
        p = audiobook.load(pid)
        snapshot = copy.deepcopy(p["chunks"])
    text = _rebuild_text(snapshot)
    known = dict(mc.DEFAULT_KNOWN_CHARACTERS)
    genders = p.get("genders") or {}
    for sp in dict.fromkeys(c["speaker"] for c in snapshot):
        if sp not in ("narrator", "unknown") and sp not in known:
            g = genders.get(sp)
            known[sp] = {"gender": g} if g in ("male", "female", "neutral") else {}
    with _lock:
        ch = _build_chunker(ChunkRequest(text=text, semantic=False, characters=known))
        new = [asdict(c) for c in ch.chunk_text(text)]
        new_genders = {k: v.get("gender", "unknown") for k, v in (ch.characters or {}).items()}

    norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()
    sm = difflib.SequenceMatcher(None, [norm(c["text"]) for c in snapshot], [norm(c["text"]) for c in new],
                                 autojunk=False)
    pairs = [(a + k, b + k) for a, b, n in sm.get_matching_blocks() for k in range(n)]

    with audiobook._lock(pid):
        p = audiobook.load(pid)
        if [c["text"] for c in p["chunks"]] != [c["text"] for c in snapshot]:
            raise HTTPException(409, "The project changed while it was being checked; try again.")
        target = copy.deepcopy(p["chunks"]) if req.dry_run else p["chunks"]
        speakers = []
        for i, j in pairs:
            c, n = target[i], new[j]
            if c["chunk_type"] == "dialogue" and n["chunk_type"] == "dialogue" and n["speaker"] != c["speaker"] \
                    and not c.get("speaker_custom"):
                speakers.append({"index": i, "from": c["speaker"], "to": n["speaker"], "text": c["text"][:80]})
                c["speaker"] = n["speaker"]
        merged = dict(genders)
        for k, g in new_genders.items():
            if merged.get(k, "unknown") == "unknown":
                merged[k] = g
        before = [(c.get("emotion"), c.get("delivery")) for c in target]
        audiobook.assign_delivery(target, merged)
        deliveries = sum(1 for c, b in zip(target, before) if (c.get("emotion"), c.get("delivery")) != b)
        if not req.dry_run:
            p["genders"] = merged
            p["delivery_model"] = audiobook.DELIVERY_MODEL
            audiobook.save(p)
    return {"matched": len(pairs), "total": len(snapshot), "speakers": speakers, "deliveries": deliveries,
            "characters": {k: v for k, v in merged.items()}}


# =============================================================================
# Voices  (Breeze TTS 2 "voice design": a natural-language instruction per character)
# =============================================================================

VOICES_FILE = Path(__file__).resolve().parent / "voices.json"
BREEZE_URL = os.environ.get("BREEZE_URL", "http://127.0.0.1:7860").rstrip("/")

PRESETS = [
    {"id": "warm-narrator", "name": "Warm Narrator", "group": "Narrators",
     "description": "A warm, mature male narrator with a rich, mid-low voice and a steady, unhurried audiobook delivery."},
    {"id": "clear-narrator", "name": "Clear Narrator", "group": "Narrators",
     "description": "A clear, articulate female narrator in her thirties with a calm, engaging, evenly paced storytelling delivery."},
    {"id": "intimate-narrator", "name": "Intimate Narrator", "group": "Narrators",
     "description": "A soft-spoken, close-mic narrator with a gentle, breathy tone, as if reading a bedtime story."},
    {"id": "bright-young-woman", "name": "Bright Young Woman", "group": "Characters",
     "description": "A bright, energetic young woman in her twenties with a clear voice and quick, expressive delivery."},
    {"id": "earnest-young-man", "name": "Earnest Young Man", "group": "Characters",
     "description": "An earnest young man in his twenties with a friendly, slightly husky voice and sincere, natural delivery."},
    {"id": "gravelly-elder", "name": "Gravelly Elder", "group": "Characters",
     "description": "An old man with a deep, gravelly, weathered voice who speaks slowly and deliberately."},
    {"id": "kind-grandmother", "name": "Kind Grandmother", "group": "Characters",
     "description": "An elderly woman with a soft, slightly thin voice and a kind, patient, affectionate manner."},
    {"id": "curious-child", "name": "Curious Child", "group": "Characters",
     "description": "A young child around eight years old with a high, lively voice, speaking with curiosity and excitement."},
    {"id": "nervous-teen", "name": "Nervous Teen", "group": "Characters",
     "description": "A nervous teenager with a slightly shaky voice who speaks quickly and hesitantly, often trailing off."},
    {"id": "gruff-soldier", "name": "Gruff Soldier", "group": "Characters",
     "description": "A gruff, battle-hardened man with a low, rough voice and short, clipped, commanding delivery."},
    {"id": "regal-noble", "name": "Regal Noble", "group": "Characters",
     "description": "A poised, aristocratic woman with a refined accent and a cool, measured, slightly haughty delivery."},
    {"id": "menacing-villain", "name": "Menacing Villain", "group": "Characters",
     "description": "A smooth, low, menacing male voice that speaks quietly and slowly with cold, controlled confidence."},
    {"id": "calm-ai", "name": "Calm AI", "group": "Special",
     "description": "A calm, precise, gender-neutral voice with an even pitch and a smooth, slightly synthetic, emotionless delivery."},
    {"id": "cheerful-sidekick", "name": "Cheerful Sidekick", "group": "Special",
     "description": "A cheerful, upbeat voice with playful energy, quick timing and a hint of comedic exaggeration."},
]


class VoiceSettings(BaseModel):
    description: str = ""
    preset: Optional[str] = None
    cfg_scale: float = Field(4.0, gt=0, le=10)
    seed: int = 42
    keep: bool = False   # manually added character, keep even without a description
    script: str = ""     # what voice takes read (8-10 s works best as a clone reference)


class CustomPreset(BaseModel):
    id: str
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)


class VoicesDoc(BaseModel):
    assignments: Dict[str, VoiceSettings] = {}
    custom_presets: list[CustomPreset] = []


def _read_voices() -> VoicesDoc:
    if VOICES_FILE.exists():
        try:
            return VoicesDoc.model_validate_json(VOICES_FILE.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"⚠ voices.json unreadable, starting fresh: {e}")
    return VoicesDoc()


@app.get("/api/voices")
def get_voices():
    return {**_read_voices().model_dump(), "presets": PRESETS, "refs": audiobook.read_refs(),
            "takes": audiobook.get_takes()}


@app.put("/api/voices")
def put_voices(doc: VoicesDoc):
    tmp = VOICES_FILE.with_suffix(".tmp")
    tmp.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(VOICES_FILE)
    return {"ok": True}


class SuggestRequest(BaseModel):
    name: str = Field(..., min_length=1)


def _story_chunk_lists() -> list:
    """Every chunk list we know: saved projects (newest first) and the last chunk result."""
    lists = []
    for d in sorted(audiobook.PROJECTS.glob("*/project.json"), key=lambda f: -f.stat().st_mtime):
        try:
            lists.append(audiobook.load(d.parent.name)["chunks"])
        except Exception:
            pass
    ws = get_workspace()
    if isinstance(ws.get("result"), dict):
        lists.append(ws["result"].get("chunks") or [])
    return lists


def _known_gender(name: str) -> str:
    g = audiobook.project_speakers()["genders"].get(name)
    if g:
        return g
    chars = (get_workspace().get("result") or {}).get("characters") or {}
    info = chars.get(name)
    return (info or {}).get("gender", "unknown") if isinstance(info, dict) else "unknown"


_llm_lock = threading.Lock()     # one generation at a time on the CPU


@app.get("/api/voices/llm")
def voice_llm_status():
    import voice_llm
    return voice_llm.status()


@app.post("/api/voices/suggest")
def suggest_voice(req: SuggestRequest):
    """Ask the local LLM for a voice description that fits what the story says about a character."""
    import voice_llm
    ctx = voice_llm.gather(req.name, _story_chunk_lists(), _known_gender(req.name))
    others = {n: v.description for n, v in _read_voices().assignments.items()
              if n != req.name and v.description.strip()}
    with _llm_lock:
        try:
            out = voice_llm.suggest(ctx, others)
        except RuntimeError as e:
            raise HTTPException(503, str(e))
    return {**out, "gender": ctx["gender"], "lines": len(ctx["lines"]), "mentions": len(ctx["mentions"])}


@app.get("/api/tts/status")
def tts_status():
    import httpx
    try:
        r = httpx.get(f"{BREEZE_URL}/health", timeout=2)
        h = r.json() if r.status_code == 200 else {}
        # older Breeze servers have no "loaded" field: they always keep the model loaded
        return {"online": r.status_code == 200, "url": BREEZE_URL,
                "loaded": h.get("loaded", True), "loading": h.get("loading", False)}
    except Exception:
        return {"online": False, "url": BREEZE_URL}


# =============================================================================
# Workspace: the story text, chunker settings and last chunk result
# =============================================================================

WORKSPACE_FILE = Path(__file__).resolve().parent / "workspace.json"


@app.get("/api/workspace")
def get_workspace():
    if WORKSPACE_FILE.exists():
        try:
            return json.loads(WORKSPACE_FILE.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"⚠ workspace.json unreadable: {e}")
    return {}


@app.put("/api/workspace")
def put_workspace(doc: Dict[str, Any] = Body(...)):
    doc = {k: doc[k] for k in ("text", "fname", "settings", "result", "updated") if k in doc}
    tmp = WORKSPACE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    tmp.replace(WORKSPACE_FILE)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(FRONTEND / "assets" / "favicon.ico")


from fastapi.staticfiles import StaticFiles  # noqa: E402
app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
