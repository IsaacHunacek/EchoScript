"""
AI review of chunk speakers and emotions with a local LLM (Ollama, qwen3:8b by default).

The model reads the script a few chunks at a time. Each call shows it the last few chunks
before and the next few after as context, with their current [speaker, emotion] labels, and
the chunks to check (marked >>) without labels, so it judges those from the text instead of
copying the old label. It answers with JSON holding the values for every checked chunk:

    {"chunks": [{"i": 12, "evidence": "'he said' after Marcus is named", "speaker": "Marcus",
                 "emotion": "tense", "delivery": "low and urgent", "grade": 5}]}

Where these differ from the current labels they replace them, after checks: a known speaker
(or a name in the nearby text), not a line that continues a speech in the same paragraph,
confirmed by a second focused read; an emotion that is a real, different feeling; a short
delivery. Changes go into a working copy as the review moves on, so later windows see the
corrected labels as their context.

Two uses:
  * right after programmatic chunking (POST /api/chunk/review): changes are applied to the
    chunker's result directly and marked, so they survive project creation;
  * on a project (POST /api/projects/{pid}/review): changes become suggestions the user applies.

One review at a time. The TTS model is unloaded first (unless a generation run needs it) so the
LLM gets the GPU.
"""
from __future__ import annotations

import os
import re
import threading
import time
import uuid
from typing import Callable, Dict, List, Optional

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

import audiobook
import voice_llm
from ml_chunker import DIALOGUE_DIRECTION, NARRATION_DIRECTION, TAG_DIRECTIONS

router = APIRouter(prefix="/api/projects")
chunk_router = APIRouter(prefix="/api/chunk")

REVIEW_MODEL = os.environ.get("REVIEW_LLM_MODEL", "qwen3:8b")
STRUCT = {"title", "chapter_heading", "scene_break", "time_jump"}
SPOKEN = {"dialogue", "internal_monologue"}
EMOTIONS = ["neutral", *DIALOGUE_DIRECTION.keys()]
BATCH = 4            # chunks checked per model call
BEFORE = 4           # chunks of context before them
AFTER = 3            # chunks of context after them
MIN_GRADE = 3        # how sure the model must be (1-5)
MIN_NARRATION_WORDS = 6   # "he said." carries no mood of its own
MAX_DELIVERY_WORDS = 14
# close emotions count as the same: swapping one for its neighbour is churn, not a fix
FAMILY = {"neutral": "n", "calm": "n", "tense": "t", "grave": "t", "fear": "t", "sad": "s", "tired": "s",
          "angry": "a", "joy": "j", "surprise": "u", "confused": "u"}

SYSTEM = (
    "You are the script editor of an audiobook. The story is split into chunks: narration, or one spoken "
    "line (DIALOGUE, or THOUGHT for inner monologue). You label who speaks each line and the emotion each "
    "chunk should be read with.\n\n"
    "You see a window of the script. Context chunks (earlier and later) show their labels in [brackets]; "
    "those may contain mistakes. Chunks marked >> have no labels: label each of them yourself, from the "
    "text. A blank line separates paragraphs; a quote that continues after \"she said\" in the same paragraph "
    "is usually the same speaker.\n"
    "For every >> chunk give:\n"
    "- evidence: first, in at most 12 words, what in the text shows who speaks and how it feels. Look for "
    "attributions right before or after the line (\"Marcus said\", \"he said\" after Marcus was named, "
    "\"another official asked\"), who was just spoken to, and the back-and-forth of the conversation.\n"
    "- speaker: for DIALOGUE and THOUGHT, a name from the character list exactly as written, or \"unknown\" "
    "if the text does not show it. For narration, \"narrator\".\n"
    "- emotion: one of " + ", ".join(EMOTIONS) + ". It must fit what the words and the scene clearly "
    "convey; plain narration and ordinary talk are \"neutral\".\n"
    "- delivery: a short reading direction, at most 12 words (like \"quietly, voice tight with fear\"), "
    "or \"\" for neutral.\n"
    "- grade: how sure you are, 1-5 (5 = the text makes it obvious).\n"
    "Answer with JSON: {\"chunks\": [{\"i\": 12, \"evidence\": \"...\", \"speaker\": \"...\", "
    "\"emotion\": \"...\", \"delivery\": \"...\", \"grade\": 4}]}"
)
SCHEMA = {
    "type": "object",
    "properties": {"chunks": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"}, "evidence": {"type": "string"}, "speaker": {"type": "string"},
                       "emotion": {"type": "string", "enum": EMOTIONS}, "delivery": {"type": "string"},
                       "grade": {"type": "integer"}},
        "required": ["i", "evidence", "speaker", "emotion", "delivery", "grade"]}}},
    "required": ["chunks"],
}

_jobs: Dict[str, dict] = {}           # project reviews, by project id
_cjobs: Dict[str, dict] = {}          # chunker reviews, by job id
_run_lock = threading.Lock()          # one review at a time


def active_model() -> str:
    """The review model if it is installed, else the small voice model."""
    if voice_llm.model_installed(REVIEW_MODEL)["installed"]:
        return REVIEW_MODEL
    return voice_llm.MODEL


def _check_ollama() -> str:
    st = voice_llm.model_installed(REVIEW_MODEL)
    if not st["online"]:
        raise HTTPException(503, f"Ollama is not running ({st['url']}).")
    model = active_model()
    if not voice_llm.model_installed(model)["installed"]:
        raise HTTPException(503, f"No review model is installed in Ollama (ollama pull {REVIEW_MODEL}).")
    return model


# ---- delivery text for an emotion (same wording as the rule-based pass) -------------

def _clean_phrase(s: Optional[str]) -> Optional[str]:
    s = re.sub(r"\s+", " ", (s or "")).strip().strip("\"'.").strip()
    s = re.sub(r"^(speak|read|say it|deliver it)\s+", "", s, flags=re.I)
    if not s or len(s.split()) > MAX_DELIVERY_WORDS or not re.search(r"[a-z]", s, re.I) or re.search(r"[{}\[\]<>]", s):
        return None
    return s[0].lower() + s[1:]


def delivery_for(c: dict, emotion: Optional[str], phrase: Optional[str] = None) -> Optional[str]:
    kind = c.get("chunk_type")
    if kind in SPOKEN:
        cues = [TAG_DIRECTIONS[t.strip("[]").lower()] for t in (c.get("expression_tags") or [])
                if t.strip("[]").lower() in TAG_DIRECTIONS]
        main = phrase or DIALOGUE_DIRECTION.get(emotion or "")
        parts = ([main] if main else []) + cues
        if kind == "internal_monologue":
            parts.append("as a quiet inner thought")
        return ("Speak " + ", ".join(dict.fromkeys(parts)) + ".") if parts else None
    if kind == "narration":
        if phrase:
            return "Read " + phrase + "."
        return NARRATION_DIRECTION.get(emotion or "")
    return None


# ---- prompt ----------------------------------------------------------------------------

def _clip(t: str, n: int) -> str:
    t = re.sub(r"\s+", " ", t or "").strip()
    return t if len(t) <= n else t[: n - 1] + "…"


def _line(c: dict, i: int, target: bool) -> str:
    kind = c.get("chunk_type")
    if kind in STRUCT:
        return f"   #{i} --- {_clip(c['text'], 60)} ---"
    label = {"dialogue": "DIALOGUE", "internal_monologue": "THOUGHT"}.get(kind, "NARRATION")
    if target:          # judged blind: shown the old labels, the model just copies them
        return f">> #{i} {label}: {_clip(c['text'], 420)}"
    emo = c.get("emotion") or "neutral"
    tags = f"[{c.get('speaker') or 'unknown'}, {emo}]" if kind in SPOKEN else f"[{emo}]"
    return f"   #{i} {label} {tags}: {_clip(c['text'], 300 if kind in SPOKEN else 260)}"


def characters_of(chunks: List[dict], genders: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    genders = genders or {}
    names = {c.get("speaker") for c in chunks} | set(genders)
    return {n: genders.get(n, "unknown") for n in sorted(n for n in names if n and n not in ("narrator", "unknown"))}


def _prompt(chunks: List[dict], targets: List[int], chars: Dict[str, str], before: int = BEFORE, after: int = AFTER) -> str:
    lo, hi = max(0, targets[0] - before), min(len(chunks), targets[-1] + after + 1)
    roster = ", ".join(f"{n} ({g})" if g in ("male", "female") else n for n, g in chars.items()) or "(none yet)"
    return (f"Characters: {roster}\n\nScript:\n" +
            "\n".join(("\n" if i > lo and chunks[i].get("paragraph") != chunks[i - 1].get("paragraph") else "") +
                      _line(chunks[i], i, i in targets) for i in range(lo, hi)) +
            f"\n\nLabel chunks {', '.join('#' + str(i) for i in targets)}.")


def _match_speaker(name: str, chars: Dict[str, str], window_text: str) -> Optional[str]:
    name = (name or "").strip().strip('"')
    if not name:
        return None
    low = name.lower()
    if low in ("unknown", "narrator", "none", "n/a"):
        return "unknown"
    for n in chars:
        if n.lower() == low:
            return n
    for n in chars:                               # "Elena" -> "Elena Reyes", "Reyes" -> "Elena Reyes"
        parts = [w.lower() for w in re.findall(r"[A-Za-z']+", n) if len(w) > 2]
        if low in parts:
            return n
    # a new character: only if the name really is in the text around the line
    if re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]+)?", name) and re.search(rf"\b{re.escape(name)}\b", window_text):
        return name
    return None


def _window_text(chunks: List[dict], i: int) -> str:
    return " ".join(c.get("text") or "" for c in chunks[max(0, i - BEFORE): i + AFTER + 1])


# ---- checking one answer ---------------------------------------------------------------

def _check(c: dict, v: dict, chars: Dict[str, str], chunks: List[dict], i: int) -> dict:
    """The parts of the model's change that pass the checks: {speaker?, emotion?, delivery?}."""
    out: dict = {}
    try:
        grade = int(v.get("grade") or 0)
    except (TypeError, ValueError):
        grade = 0
    if grade < MIN_GRADE:
        return out
    kind = c.get("chunk_type")
    # speaker
    if kind in SPOKEN and v.get("speaker") and not c.get("speaker_custom"):
        sp = _match_speaker(v.get("speaker"), chars, _window_text(chunks, i))
        cur = c.get("speaker") or "unknown"
        if sp and sp != "unknown" and sp != cur and (cur == "unknown" or grade >= 4)                 and not _paragraph_speaker(chunks, i, cur):
            out["speaker"] = sp
    # emotion
    emo = (v.get("emotion") or "").lower().strip()
    cur_emo = c.get("emotion") or "neutral"
    # only a different, real feeling counts: a blind "neutral" against the rules' pick was mostly churn
    if emo in EMOTIONS and FAMILY[emo] != "n" and FAMILY[emo] != FAMILY[cur_emo] and not c.get("delivery_custom"):
        short = kind == "narration" and len((c.get("text") or "").split()) < MIN_NARRATION_WORDS
        allowed = (kind in SPOKEN) or (kind == "narration" and emo in NARRATION_DIRECTION)
        if allowed and not short:
            out["emotion"] = emo
            out["delivery"] = delivery_for(c, emo, _clean_phrase(v.get("delivery")))
    return out


def _paragraph_speaker(chunks: List[dict], i: int, cur: str) -> bool:
    """True when an earlier line of the same paragraph has the same speaker: the line continues that
    speech ("Please explain it again," one senator said. "In simple terms."), which the rules get right."""
    par = chunks[i].get("paragraph")
    if par is None or cur in ("unknown", "narrator"):
        return False
    for j in range(i - 1, -1, -1):
        c = chunks[j]
        if c.get("paragraph") != par:
            return False
        if c.get("chunk_type") in SPOKEN:
            return c.get("speaker") == cur
    return False


def _apply(c: dict, change: dict, why: str, model: str) -> dict:
    """Write a checked change into a chunk; returns what it replaced."""
    old = {"speaker": c.get("speaker"), "emotion": c.get("emotion") or "neutral", "delivery": c.get("delivery")}
    if "speaker" in change:
        c["speaker"] = change["speaker"]
        c["speaker_custom"] = True
        c["speaker_source"] = "review"
    if "emotion" in change:
        c["emotion"] = None if change["emotion"] == "neutral" else change["emotion"]
        c["delivery"] = change.get("delivery")
        c["delivery_custom"] = True
        c["delivery_source"] = "review"
    c["review"] = {"model": model, "at": int(time.time()), "why": why,
                   "from": {k: old[k] for k in ("speaker", "emotion") if k in change}}
    return old


# ---- the core: windows over a working copy -----------------------------------------------

def _ask(chunks: List[dict], targets: List[int], chars: Dict[str, str], gpu: bool, model: str,
         temperature: float = 0.2, before: int = BEFORE, after: int = AFTER) -> Dict[int, dict]:
    try:
        out = voice_llm.chat([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": _prompt(chunks, targets, chars, before, after)}], SCHEMA,
                             num_predict=80 * len(targets) + 80, temperature=temperature, num_ctx=8192,
                             gpu=gpu and not _generating(), model=model)
    except RuntimeError as e:
        if "not reachable" in str(e) or "not installed" in str(e):
            raise
        return {}                                   # one bad answer: skip this window
    got: Dict[int, dict] = {}
    for v in out.get("chunks") or []:
        try:
            i = int(v.get("i"))
        except (TypeError, ValueError):
            continue
        if i in targets:
            got[i] = v
    return got


def _confirm_speaker(chunks: List[dict], i: int, speaker: str, chars: Dict[str, str], gpu: bool, model: str) -> bool:
    """A speaker change must survive a second, focused read: this line alone, more context before it."""
    v = _ask(chunks, [i], chars, gpu, model, temperature=0.6, before=BEFORE + 2, after=AFTER).get(i)
    return bool(v) and _match_speaker(v.get("speaker"), chars, _window_text(chunks, i)) == speaker


def review_chunks(chunks: List[dict], chars: Dict[str, str], gpu: bool, model: str,
                  only: Optional[List[int]] = None, progress: Optional[Callable[[int, int], None]] = None,
                  cancelled: Optional[Callable[[], bool]] = None, changes: Optional[List[dict]] = None) -> List[dict]:
    """Review `chunks` in place. Returns the accepted changes:
    [{index, speaker?, emotion?, delivery?, old: {...}, why, grade}]"""
    todo = [i for i, c in enumerate(chunks) if c.get("chunk_type") not in STRUCT
            and re.search(r"\w", c.get("text") or "") and (only is None or i in only)]
    total = len(todo)
    changes = [] if changes is None else changes      # the caller may pass its own list to watch it grow
    done = 0
    if progress:
        progress(0, total)
    for b in range(0, total, BATCH):
        if cancelled and cancelled():
            break
        targets = todo[b:b + BATCH]
        for i, v in sorted(_ask(chunks, targets, chars, gpu, model).items()):
            c = chunks[i]
            ok = _check(c, v, chars, chunks, i)
            if "speaker" in ok and not _confirm_speaker(chunks, i, ok["speaker"], chars, gpu, model):
                ok = {k: x for k, x in ok.items() if k != "speaker"}
            if not ok:
                continue
            why = _clip(v.get("evidence") or v.get("why") or "", 90)
            old = _apply(c, ok, why, model)
            if "speaker" in ok and ok["speaker"] not in chars:
                chars[ok["speaker"]] = "unknown"
            changes.append({"index": i, **ok, "old": old, "why": why,
                            "grade": max(1, min(5, int(v.get("grade") or 1))), "text": c.get("text") or ""})
        done += len(targets)
        if progress:
            progress(done, total)
    return changes


# ---- GPU handover ------------------------------------------------------------------------

def _generating() -> bool:
    return bool(audiobook.worker.current or audiobook.worker.queue)


def _unload_tts() -> bool:
    """Free the TTS model while the LLM works, unless a generation run needs it.
    True when the GPU is free for the LLM."""
    if _generating():
        return False
    try:
        r = httpx.post(f"{audiobook.BREEZE_URL}/v1/unload", timeout=10)
        return r.status_code == 200
    except httpx.HTTPError:
        return True                 # no TTS server running: nothing holds the GPU


def _take_gpu() -> bool:
    gpu = _unload_tts()
    voice_llm.unload()              # every Ollama model: a copy loaded on the CPU would otherwise be reused
    return gpu


# ---- project review: changes become suggestions --------------------------------------------

def _status(pid: str) -> dict:
    j = _jobs.get(pid)
    if not j:
        return {"running": False, "done": 0, "total": 0, "suggestions": [], "error": None, "finished": None}
    return {k: j.get(k) for k in ("running", "done", "total", "suggestions", "error", "finished", "started", "device", "model")}


def _run(pid: str, only: Optional[List[int]]) -> None:
    job = _jobs[pid]
    try:
        with _run_lock:
            gpu = _take_gpu()
            job["device"] = "GPU" if gpu else "CPU"
            with audiobook._lock(pid):
                p = audiobook.load(pid)
                original = [dict(c) for c in p["chunks"]]
                chars = characters_of(p["chunks"], p.get("genders"))
            work = [dict(c) for c in original]          # the model's fixes go here, the project is untouched

            def prog(d, t):
                job["done"], job["total"] = d, t
            for ch in review_chunks(work, chars, gpu, job["model"], only, prog, lambda: job.get("cancel")):
                i, c = ch["index"], original[i]
                if "speaker" in ch:
                    _add(job, i, c, "speaker", ch["old"]["speaker"] or "unknown", ch["speaker"], ch, None)
                if "emotion" in ch:
                    _add(job, i, c, "emotion", ch["old"]["emotion"], ch["emotion"], ch, ch.get("delivery"))
    except Exception as e:
        job["error"] = str(e)
    finally:
        job["running"] = False
        job["finished"] = time.time()


def _add(job, i, c, kind, frm, to, ch, delivery):
    job["suggestions"].append({"id": len(job["suggestions"]), "index": i, "kind": kind, "from": frm, "to": to,
                               "delivery": delivery, "grade": ch["grade"], "why": ch["why"],
                               "text": _clip(c["text"], 110), "_key": c["text"], "applied": False})


class ReviewRequest(BaseModel):
    indices: Optional[List[int]] = None       # None = every chunk


class ApplyRequest(BaseModel):
    ids: Optional[List[int]] = None           # None = every suggestion not yet applied


@router.post("/{pid}/review")
def start_review(pid: str, req: ReviewRequest):
    audiobook.load(pid)                       # 404 if missing
    if _jobs.get(pid, {}).get("running"):
        raise HTTPException(409, "A review of this project is already running.")
    model = _check_ollama()
    _jobs[pid] = {"running": True, "done": 0, "total": 0, "suggestions": [], "error": None,
                  "finished": None, "started": time.time(), "model": model}
    threading.Thread(target=_run, args=(pid, req.indices), daemon=True).start()
    return _status(pid)


@router.get("/{pid}/review")
def review_status(pid: str):
    s = _status(pid)
    s["suggestions"] = [{k: v for k, v in x.items() if not k.startswith("_")} for x in s["suggestions"]]
    s["model"] = s.get("model") or active_model()
    return s


@router.delete("/{pid}/review")
def dismiss_review(pid: str):
    j = _jobs.get(pid)
    if j and j["running"]:
        j["cancel"] = True
    else:
        _jobs.pop(pid, None)
    return {"ok": True}


@router.post("/{pid}/review/apply")
def apply_review(pid: str, req: ApplyRequest):
    j = _jobs.get(pid)
    if not j:
        raise HTTPException(404, "No review for this project.")
    want = None if req.ids is None else set(req.ids)
    applied = skipped = 0
    with audiobook._lock(pid):
        p = audiobook.load(pid)
        busy = set(audiobook.worker.queued(pid))
        cur = audiobook.worker.snapshot(pid)["current"]
        if cur is not None:
            busy.add(cur)
        for s in j["suggestions"]:
            if s["applied"] or (want is not None and s["id"] not in want):
                continue
            i = s["index"]
            if i >= len(p["chunks"]) or p["chunks"][i]["text"] != s["_key"] or i in busy:
                skipped += 1                   # the chunk changed (or is generating) since the review
                continue
            c = p["chunks"][i]
            if s["kind"] == "speaker":
                c["speaker"] = s["to"]
                c["speaker_custom"] = True
                c["speaker_source"] = "review"
                if s["to"] not in (p.get("genders") or {}):
                    p.setdefault("genders", {})[s["to"]] = "unknown"
            else:
                emo = None if s["to"] == "neutral" else s["to"]
                c["emotion"] = emo
                c["delivery"] = s.get("delivery") or delivery_for(c, emo)
                c["delivery_custom"] = True
                c["delivery_source"] = "review"
            c["review"] = {"model": j.get("model"), "at": int(time.time()), "why": s["why"]}
            s["applied"] = True
            applied += 1
        audiobook.save(p)
    return {"applied": applied, "skipped": skipped}


# ---- chunker review: right after programmatic chunking, changes applied directly -----------

class ChunkReviewRequest(BaseModel):
    chunks: List[dict]
    characters: Optional[Dict[str, dict]] = None    # {name: {gender, ...}} from /api/chunk


def _cstatus(j: dict, full: bool) -> dict:
    s = {k: j.get(k) for k in ("id", "running", "done", "total", "error", "finished", "started", "device", "model")}
    s["changes"] = [{k: v for k, v in c.items() if k != "text"} for c in j["changes"]]
    if full and not j["running"]:
        s["chunks"] = j["chunks"]
    return s


def _crun(jid: str) -> None:
    j = _cjobs[jid]
    try:
        with _run_lock:
            if j.get("cancel"):
                return
            gpu = _take_gpu()
            j["device"] = "GPU" if gpu else "CPU"

            def prog(d, t):
                j["done"], j["total"] = d, t
            review_chunks(j["chunks"], j["chars"], gpu, j["model"], None, prog, changes=j["changes"], cancelled=
                                         lambda: j.get("cancel"))
    except Exception as e:
        j["error"] = str(e)
    finally:
        j["running"] = False
        j["finished"] = time.time()


@chunk_router.get("/review")
def chunk_review_info():
    st = voice_llm.model_installed(REVIEW_MODEL)
    model = active_model() if st["online"] else REVIEW_MODEL
    return {"online": st["online"], "model": model, "preferred": REVIEW_MODEL,
            "installed": st["online"] and voice_llm.model_installed(model)["installed"]}


@chunk_router.post("/review")
def start_chunk_review(req: ChunkReviewRequest):
    model = _check_ollama()
    for old in [k for k, v in _cjobs.items() if not v["running"] and time.time() - (v["finished"] or 0) > 3600]:
        _cjobs.pop(old, None)
    chunks = [dict(c) for c in req.chunks]
    genders = {k: (v or {}).get("gender") or "unknown" for k, v in (req.characters or {}).items()}
    jid = uuid.uuid4().hex[:12]
    _cjobs[jid] = {"id": jid, "running": True, "done": 0, "total": 0, "changes": [], "error": None,
                   "finished": None, "started": time.time(), "model": model, "chunks": chunks,
                   "chars": characters_of(chunks, genders)}
    threading.Thread(target=_crun, args=(jid,), daemon=True).start()
    return _cstatus(_cjobs[jid], False)


@chunk_router.get("/review/{jid}")
def chunk_review_status(jid: str):
    j = _cjobs.get(jid)
    if not j:
        raise HTTPException(404, "No such review.")
    return _cstatus(j, True)


@chunk_router.delete("/review/{jid}")
def cancel_chunk_review(jid: str):
    j = _cjobs.get(jid)
    if j:
        j["cancel"] = True
    return {"ok": True}
