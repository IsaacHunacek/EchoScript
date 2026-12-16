"""
Voice descriptions written by a small local LLM (Ollama, CPU).

For one character we collect what the story says about them (their own lines, the
narration that mentions them, how they usually sound, their gender) and ask the model
for a one-sentence voice-design instruction in the same style as the presets.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("VOICE_LLM_MODEL", "qwen3:1.7b")
USE_GPU = os.environ.get("VOICE_LLM_GPU", "0") == "1"     # CPU + RAM by default, so the GPU stays free for TTS

STRUCT_TYPES = {"title", "chapter_heading", "scene_break", "time_jump"}
TITLES = {"dr", "mr", "mrs", "ms", "miss", "sir", "lady", "lord", "prof", "professor", "captain", "the"}
MAX_LINES, MAX_MENTIONS, MAX_NARRATION = 8, 8, 6

EXAMPLES = [
    "A warm, mature male narrator with a rich, mid-low voice and a steady, unhurried audiobook delivery.",
    "A bright, energetic young woman in her twenties with a clear voice and quick, expressive delivery.",
    "A gruff, battle-hardened man with a low, rough voice and short, clipped, commanding delivery.",
    "An elderly woman with a soft, slightly thin voice and a kind, patient, affectionate manner.",
]

SYSTEM = (
    "You are the casting director for an audiobook. You write voice descriptions that a "
    "text-to-speech voice designer turns into a voice.\n"
    "Rules for the description:\n"
    "- One sentence, 15 to 35 words, starting with \"A\" or \"An\".\n"
    "- Say the gender, an approximate age, pitch, voice texture, pace and attitude.\n"
    "- Mention an accent only if the story clearly suggests one.\n"
    "- Describe only how the voice sounds. No names, no plot, no quotes, no job titles unless they shape the voice.\n"
    "- Make it clearly different from the voices other characters already have.\n"
    "Examples of the style:\n" + "\n".join(f"- {e}" for e in EXAMPLES) +
    "\nAnswer with JSON: {\"description\": \"...\", \"reason\": \"a few words on why\"}."
)

SCHEMA = {
    "type": "object",
    "properties": {"description": {"type": "string"}, "reason": {"type": "string"}},
    "required": ["description", "reason"],
}


# ---- context from the story -------------------------------------------------

def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?…])[\"”’]?\s+", text or "") if s.strip()]


def _name_pattern(name: str) -> Optional[re.Pattern]:
    tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z'\-]+", name) if t.lower().rstrip(".") not in TITLES and len(t) > 2]
    if not tokens:
        return None
    return re.compile(r"\b(?:" + "|".join(map(re.escape, tokens)) + r")\b", re.I)


def gather(name: str, chunk_lists: Iterable[List[dict]], gender: str = "unknown") -> dict:
    """What the story says about `name`, from every chunk list given (projects, last chunk result)."""
    lines: List[str] = []
    mentions: List[str] = []
    narration: List[str] = []
    emotions: Counter = Counter()
    seen = set()
    pat = None if name == "narrator" else _name_pattern(name)

    for chunks in chunk_lists:
        for c in chunks or []:
            ctype, text = c.get("chunk_type"), (c.get("text") or "").strip()
            if not text or ctype in STRUCT_TYPES or text in seen:
                continue
            seen.add(text)
            speaker = c.get("speaker")
            if name == "narrator":
                if ctype == "narration" and len(narration) < MAX_NARRATION and len(text) > 60:
                    narration.append(text[:400])
                continue
            if speaker == name and ctype == "dialogue":
                emo = c.get("emotion") or "neutral"
                emotions[emo] += 1
                if len(lines) < MAX_LINES:
                    lines.append(text[:220] + (f"  [{emo}]" if emo not in ("neutral", None) else ""))
            elif ctype == "narration" and pat:
                for s in _sentences(text):
                    if len(mentions) < MAX_MENTIONS and pat.search(s) and s not in mentions:
                        mentions.append(s[:300])
    return {"name": name, "gender": gender, "lines": lines, "mentions": mentions,
            "narration": narration, "emotions": dict(emotions.most_common(4))}


def _prompt(ctx: dict, others: Dict[str, str]) -> str:
    parts = []
    if ctx["name"] == "narrator":
        parts.append("Cast the NARRATOR of this audiobook. Match the voice to the genre and tone of these passages:")
        parts += [f"- {t}" for t in ctx["narration"]] or ["- (no narration found)"]
    else:
        g = ctx["gender"]
        parts.append(f"Cast the character \"{ctx['name']}\"" +
                     (f" ({g})." if g in ("male", "female") else "."))
        if g in ("male", "female"):
            parts.append(f"The character is {g}; the voice must be {g}.")
        if ctx["mentions"]:
            parts.append("What the narration says about them:")
            parts += [f"- {m}" for m in ctx["mentions"]]
        if ctx["lines"]:
            parts.append("Things they say (with the emotion detected):")
            parts += [f"- {l}" for l in ctx["lines"]]
        if ctx["emotions"]:
            parts.append("Usual mood: " + ", ".join(f"{k} ({v})" for k, v in ctx["emotions"].items()))
    if others:
        parts.append("Voices other characters already have (sound different from these):")
        parts += [f"- {n}: {d}" for n, d in list(others.items())[:8]]
    return "\n".join(parts)


# ---- the model ---------------------------------------------------------------

def status() -> dict:
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        installed = MODEL in names or f"{MODEL}:latest" in names
        return {"online": True, "model": MODEL, "installed": installed, "url": OLLAMA_URL}
    except Exception:
        return {"online": False, "model": MODEL, "installed": False, "url": OLLAMA_URL}


def _gender_clash(desc: str, gender: str) -> bool:
    d = " " + desc.lower() + " "
    male = re.search(r"\b(man|male|boy|gentleman|he|his)\b", d)
    female = re.search(r"\b(woman|female|girl|lady|she|her)\b", d)
    return bool((gender == "female" and male and not female) or (gender == "male" and female and not male))


def _clean(desc: str) -> str:
    desc = re.sub(r"\s+", " ", desc or "").strip().strip('"').strip()
    if desc and not desc.endswith("."):
        desc += "."
    return desc


NARRATOR_RE = re.compile(r"\bnarrator\b", re.I)
ACCENT_RE = re.compile(r"\baccent", re.I)
ACCENT_CLAUSE_RE = re.compile(r",?\s*(?:and\s+|with\s+)?(?:a|an)?\s*[^,.]*\baccent[^,.]*", re.I)


def _story_mentions_accent(prompt: str) -> bool:
    return bool(ACCENT_RE.search(prompt.split("Voices other characters")[0]))


def _soft_problem(desc: str, ctx: dict, prompt: str) -> Optional[str]:
    if ctx["name"] != "narrator" and NARRATOR_RE.search(desc):
        return "This is a character in the story, not the narrator. Do not use the word narrator."
    if ACCENT_RE.search(desc) and not _story_mentions_accent(prompt):
        return "The story does not mention an accent. Rewrite the description without an accent."
    return None


def _scrub(desc: str, ctx: dict, prompt: str) -> str:
    if ctx["name"] != "narrator":
        desc = re.sub(r"\bmale narrator\b", "man", desc, flags=re.I)
        desc = re.sub(r"\bfemale narrator\b", "woman", desc, flags=re.I)
        desc = NARRATOR_RE.sub("speaker", desc)
    if not _story_mentions_accent(prompt):
        desc = ACCENT_CLAUSE_RE.sub("", desc)
    return _clean(desc)


def suggest(ctx: dict, others: Dict[str, str], temperature: float = 0.6) -> dict:
    prompt = _prompt(ctx, others)
    last_err, fallback = None, None
    for attempt in range(3):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        if attempt and last_err:
            msgs.append({"role": "user", "content": last_err})
        try:
            r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
                "model": MODEL, "messages": msgs, "stream": False, "think": False,
                "format": SCHEMA, "keep_alive": "10m",
                "options": {"temperature": temperature + 0.15 * attempt, "num_ctx": 4096, "num_predict": 200,
                            **({} if USE_GPU else {"num_gpu": 0})},
            })
        except httpx.HTTPError as e:
            raise RuntimeError(f"Ollama not reachable at {OLLAMA_URL}: {e}") from e
        if r.status_code == 404:
            raise RuntimeError(f"Model {MODEL} is not installed in Ollama (ollama pull {MODEL}).")
        r.raise_for_status()
        content = r.json().get("message", {}).get("content", "")
        try:
            out = json.loads(content)
        except json.JSONDecodeError:
            last_err = "Answer only with the JSON object."
            continue
        desc = _clean(out.get("description", ""))
        words = len(desc.split())
        if words < 8 or words > 60:
            last_err = "The description must be one sentence of 15 to 35 words."
            continue
        if _gender_clash(desc, ctx.get("gender", "unknown")):
            last_err = f"The character is {ctx['gender']}. Rewrite the description with a {ctx['gender']} voice."
            continue
        result = {"description": desc, "reason": (out.get("reason") or "").strip(), "prompt": prompt}
        soft = _soft_problem(desc, ctx, prompt)
        if soft:
            fallback, last_err = result, soft
            continue
        return result
    if fallback:                       # only small slips left: fix them ourselves
        fallback["description"] = _scrub(fallback["description"], ctx, prompt)
        return fallback
    raise RuntimeError("The model did not give a usable description; try again.")


# ---- shared helpers for other LLM jobs (chunk review) ------------------------------

def chat(messages: List[dict], schema: dict, num_predict: int = 400, temperature: float = 0.3,
         num_ctx: int = 8192, gpu: Optional[bool] = None, model: Optional[str] = None) -> dict:
    """One JSON-shaped answer from the local model. Raises RuntimeError on failure.
    gpu=None follows VOICE_LLM_GPU; True lets Ollama use the GPU (only when the TTS model is unloaded)."""
    use_gpu = USE_GPU if gpu is None else gpu
    model = model or MODEL
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
            "model": model, "messages": messages, "stream": False, "think": False,
            "format": schema, "keep_alive": "10m",
            "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict,
                        **({} if use_gpu else {"num_gpu": 0})},
        })
    except httpx.HTTPError as e:
        raise RuntimeError(f"Ollama not reachable at {OLLAMA_URL}: {e}") from e
    if r.status_code == 404:
        raise RuntimeError(f"Model {model} is not installed in Ollama (ollama pull {model}).")
    if r.status_code != 200:
        raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:200]}")
    content = r.json().get("message", {}).get("content", "")
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise RuntimeError("The model did not answer with JSON.") from e


def unload(model: Optional[str] = None) -> bool:
    """Free a model's memory now (Ollama would otherwise keep it for keep_alive).
    model=None frees every model Ollama has loaded."""
    try:
        names = [model] if model else [m.get("name") for m in httpx.get(f"{OLLAMA_URL}/api/ps", timeout=5).json().get("models", [])]
        for n in names:
            httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": n, "keep_alive": 0}, timeout=15)
        return True
    except (httpx.HTTPError, ValueError):
        return False


def model_installed(model: str) -> dict:
    try:
        names = [m.get("name", "") for m in httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3).json().get("models", [])]
        return {"online": True, "installed": model in names or f"{model}:latest" in names, "model": model, "url": OLLAMA_URL}
    except Exception:
        return {"online": False, "installed": False, "model": model, "url": OLLAMA_URL}
