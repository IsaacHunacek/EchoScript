#!/usr/bin/env python3
"""
ML-based Text Chunking for Audiobook TTS Generation  --  v4 (duration-aware)

Chunks are sized by *estimated spoken duration* (default: at most 20 s of audio
per chunk, with a safety margin) instead of a raw character count.

Highlights
----------
* DurationEstimator   syllable + punctuation based speech-time model, calibratable
                      against real TTS output (`chunker.calibrate([...])`).
* SemanticSplitter    sentence-aware, abbreviation-safe splitting; oversized
                      sentences are cut at clause boundaries; chunks are packed
                      with dynamic programming so lengths are balanced (no 1-word
                      orphans) and cuts prefer topic shifts when
                      sentence-transformers is installed.
* SpeakerAttributor   position-based quote attribution (no more substring
                      look-ups): speech tags, action beats, split quotes,
                      multi-paragraph quotes, pronoun resolution (coreferee ->
                      gender -> recency) and turn-taking fallback.
* CharacterRegistry   characters / aliases / genders / mention index (testable
                      without spaCy). Special characters (e.g. an AI) are
                      configurable via `known_characters` instead of hard-coded.
* Output              every AudioChunk carries `est_duration`, `pause_after_ms`
                      and `paragraph` so the audio stitching stage can use them.

Quick start
-----------
    chunker = MLChunker(use_emotion=False, max_seconds=20)
    chunks = chunker.chunk_text(open("story.txt", encoding="utf-8").read())
    print_summary(chunks, max_seconds=20)
    chunks_to_json(chunks, "chunks.json")

CLI:  python ml_chunker.py story.txt --max-seconds 20 --emotion
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# =============================================================================
# Constants
# =============================================================================

SPEECH_VERBS = (
    "said", "asked", "replied", "answered", "responded", "whispered", "shouted",
    "murmured", "exclaimed", "ordered", "breathed", "gasped", "sighed", "laughed",
    "muttered", "cried", "yelled", "snapped", "exhaled", "returned", "echoed",
    "boomed", "called", "spoke", "added", "continued", "demanded", "insisted",
    "suggested", "offered", "warned", "admitted", "agreed", "announced", "urged",
    "pleaded", "protested", "hissed", "growled", "stammered", "stuttered",
    "mumbled", "declared", "observed", "remarked", "retorted", "explained",
    "interrupted", "conceded", "scoffed", "sneered", "groaned", "whimpered",
    "sobbed", "chuckled", "grumbled", "barked", "teased", "ventured", "begged",
    "commanded", "instructed", "promised", "reminded", "noted", "confessed",
    "stated", "cautioned", "bellowed", "screamed", "roared", "sang", "cheered",
    "wailed", "squeaked", "drawled",
)
THOUGHT_VERBS = ("thought", "wondered", "mused", "reflected", "pondered")
ATTRIBUTION_VERBS = SPEECH_VERBS + THOUGHT_VERBS

ATTRIBUTION_VERBS_SET = set(ATTRIBUTION_VERBS)
SPEECH_LEMMAS = {"say", "ask", "reply", "answer", "whisper", "shout", "murmur", "mutter", "exclaim",
                 "yell", "snap", "call", "add", "continue", "demand", "insist", "explain", "admit",
                 "announce", "declare", "hiss", "growl", "stammer", "mumble", "speak", "tell", "think"}
HUMAN_ACTION_LEMMAS = {
    "look", "glance", "stare", "gaze", "watch", "turn", "nod", "smile", "grin", "frown", "shrug",
    "sigh", "laugh", "chuckle", "hesitate", "swallow", "enter", "walk", "stand", "sit", "lean",
    "step", "reach", "wince", "blink", "pause", "gasp", "feel", "know", "want", "follow", "rub",
    "notice", "realize", "realise", "wonder", "decide", "breathe", "cry", "pace", "grab", "point",
    "shake", "rise", "kneel", "run", "hurry", "return", "arrive", "leave", "wait", "listen", "type",
    "emerge", "hand", "carry", "close", "open", "sip", "drink", "hold", "grip", "clutch", "climb",
    "glare", "squint", "exhale", "inhale", "smirk", "scowl", "tremble", "shiver", "freeze", "flinch",
    "slam", "pull", "push", "lift", "drop", "throw", "catch", "touch", "hug", "stride", "stagger",
    "rush", "crouch", "lie", "wake", "sleep", "jump", "stumble", "approach", "cross", "join", "sit",
    "settle", "slump", "straighten", "brace", "study", "examine", "read", "scan", "check", "tap",
}

# people referred to by role rather than name: "one senator said", "the general asked"
ROLE_NOUNS = {
    "senator", "official", "officer", "general", "soldier", "guard", "captain", "commander", "colonel",
    "sergeant", "lieutenant", "admiral", "major", "doctor", "nurse", "surgeon", "reporter", "journalist",
    "president", "minister", "secretary", "ambassador", "delegate", "diplomat", "chairman", "chairwoman",
    "congressman", "congresswoman", "representative", "governor", "mayor", "judge", "lawyer", "detective",
    "agent", "inspector", "sheriff", "deputy", "pilot", "technician", "engineer", "scientist",
    "researcher", "analyst", "aide", "assistant", "operator", "controller", "director", "professor",
    "student", "teacher", "priest", "pastor", "monk", "nun", "king", "queen", "prince", "princess",
    "stranger", "man", "woman", "boy", "girl", "child", "kid", "old man", "old woman", "voice",
    "driver", "clerk", "waiter", "waitress", "bartender", "guide", "merchant", "farmer", "sailor",
    "spokesperson", "spokesman", "spokeswoman", "host", "anchor", "announcer", "witness", "survivor",
}
ROLE_GENDER = {"man": "male", "boy": "male", "old man": "male", "king": "male", "prince": "male",
               "chairman": "male", "congressman": "male", "spokesman": "male", "priest": "male",
               "monk": "male", "waiter": "male",
               "woman": "female", "girl": "female", "old woman": "female", "queen": "female",
               "princess": "female", "chairwoman": "female", "congresswoman": "female",
               "spokeswoman": "female", "nun": "female", "waitress": "female"}
_ROLE_DET = r"(?:the|a|an|one|another|some|that|this|second|third|first)"

STRUCTURAL_TYPES = {"title", "chapter_heading", "scene_break", "time_jump"}

# Suggested pause AFTER a chunk (milliseconds) - consumed by the audio stitcher.
PAUSE_MS = {
    "piece": 80,          # between pieces of one long sentence/quote
    "segment": 150,       # dialogue <-> narration inside a paragraph
    "paragraph": 500,     # end of paragraph
    "title": 1200,
    "chapter_heading": 1800,
    "scene_break": 1500,
    "time_jump": 900,
}

MALE_TITLES = {"mr", "mister", "sir", "lord", "king", "prince", "duke", "father",
               "brother", "uncle", "master", "baron", "count"}
FEMALE_TITLES = {"mrs", "ms", "miss", "lady", "queen", "princess", "duchess",
                 "mother", "sister", "aunt", "madam", "madame", "dame",
                 "baroness", "countess"}
ALL_TITLES = MALE_TITLES | FEMALE_TITLES | {"dr", "prof", "professor", "captain",
                                            "capt", "general", "colonel", "sergeant"}

# common given names (no gender library is required; gender-guesser is used too when installed)
MALE_NAMES = set("""
james john robert michael william david thomas charles jalen marcus alexander harry ron arthur george
fred percy draco severus albus sirius remus tom lucius richard joseph christopher daniel matthew anthony
mark donald steven paul andrew joshua kenneth kevin brian edward ronald timothy jason jeffrey ryan jacob
gary nicholas eric jonathan stephen larry justin scott brandon benjamin samuel gregory frank alex raymond
patrick jack dennis jerry tyler aaron jose adam henry nathan douglas zachary peter kyle walter ethan
jeremy harold keith christian roger noah gerald carl terry sean austin arthur lawrence jesse dylan bryan
joe jordan billy bruce albert willie gabriel logan alan juan wayne roy ralph randy eugene vincent russell
elijah louis bobby philip johnny liam lucas mason oliver elias leo hugo felix oscar max victor ivan
dmitri sergei mikhail nikolai pavel yuri andrei omar ahmed ali hassan karim tariq rafael diego carlos
miguel luis javier antonio mateo santiago pablo marco luca giovanni hans klaus franz kai kenji hiroshi
takeshi wei jun chen raj arjun vikram ravi sanjay kofi kwame malik darius cyrus silas jasper rowan
finn declan connor caleb isaac owen theo julian adrian sebastian dominic xavier zane reid grant cole
blake wade chase cody derek travis troy marshall vance garrett nolan simon martin colin graham ian
neil stuart malcolm duncan angus ewan callum rhys gareth evan morgan
""".split())
FEMALE_NAMES = set("""
mary patricia jennifer linda elizabeth sarah emily liora mira anna emma hermione ginny molly lily
minerva bellatrix narcissa luna cho fleur elena barbara susan jessica karen nancy lisa betty margaret
sandra ashley kimberly donna michelle dorothy carol amanda melissa deborah stephanie rebecca sharon
laura cynthia kathleen amy angela shirley helen anna brenda pamela nicole samantha katherine christine
debra rachel carolyn janet catherine maria heather diane ruth julie olivia joyce virginia victoria kelly
lauren christina joan evelyn judith megan andrea cheryl hannah jacqueline martha gloria teresa ann sara
madison frances kathryn janice jean abigail alice judy sophia grace denise amber doris marilyn danielle
beverly isabella theresa diana natalie brittany charlotte marie kayla alexis lori ava mia chloe zoe
ella aria nora hazel aurora violet stella maya leah naomi ruby iris ivy clara alice eva sofia lucia
valentina camila isabel elena ana carmen rosa ines paula irina natasha olga svetlana tatiana katya
yuki akiko mei lin priya anjali aisha fatima layla amira yasmin noor zara leila nadia ingrid freya
astrid sigrid greta helga margot colette juliette amelie celine elise vivian miriam esther rosalind
imogen harriet beatrice eleanor penelope matilda sienna willow jade skye maeve niamh siobhan fiona
""".split())
STOP_NAMES = {"Okay", "Ok", "Oh", "Yes", "No", "Hey", "God", "Well", "Please",
              "Thanks", "Sorry", "Hello", "Hi", "Mom", "Dad", "Sir", "Madam"}

GENDER_PRONOUN_WEIGHTS = {
    "he": 1.0, "his": 1.0, "himself": 1.0, "him": 0.0,
    "she": 1.0, "hers": 1.0, "herself": 1.0, "her": 0.5,
}
GENDER_PRONOUN_RE = re.compile(r"\b(he|his|himself|him|she|hers|herself|her)\b", re.I)


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class AudioChunk:
    """A chunk of text for TTS processing."""
    text: str
    speaker: str
    chunk_type: str  # dialogue | narration | internal_monologue | title | chapter_heading | scene_break | time_jump
    index: int
    expression_tags: List[str] = field(default_factory=list)
    est_duration: float = 0.0     # estimated seconds of speech
    pause_after_ms: int = 0       # suggested silence after this chunk
    paragraph: int = -1           # source paragraph number (where the chunk ends)
    para_start: int = -1          # paragraph where the chunk starts (differs after merging)
    emotion: Optional[str] = None # detected emotion (fear, tense, sad, ...) from the line + its context
    delivery: Optional[str] = None  # natural-language performance direction for the TTS model


@dataclass
class _Unit:
    """Intermediate, not-yet-sized piece of text (one dialogue/narration segment)."""
    text: str
    speaker: str
    kind: str
    para: int
    para_end: bool = False
    tags: List[str] = field(default_factory=list)
    inner: str = ""      # dialogue without quotes (for emotion detection)
    context: str = ""    # attribution clause bound to this quote (for expression cues)


@dataclass
class Attribution:
    speaker: str = "unknown"
    clause: str = ""
    source: str = "none"


# =============================================================================
# Duration estimation
# =============================================================================

class DurationEstimator:
    """
    Estimates how long a text takes to speak.

    seconds = syllables / syllables_per_second + punctuation pauses + non-verbal tags
    3.8 syl/s is roughly 155 wpm of audiobook narration. Calibrate against real
    output with `calibrate([(text, measured_seconds), ...])`.
    """

    TAG_RE = re.compile(r"\[[A-Za-z][A-Za-z :_\-]{0,24}\]")
    WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|\d+")
    NONVERBAL = ("[laugh", "[sigh", "[gasp", "[crying", "[clears throat", "[smirk")

    def __init__(self, syllables_per_second: float = 3.8, scale: float = 1.0):
        self.sps = syllables_per_second
        self.scale = scale

    @staticmethod
    def count_syllables(word: str) -> int:
        if word.isdigit():
            return max(1, math.ceil(len(word) * 1.5))
        w = re.sub(r"[^a-z]", "", word.lower())
        if not w:
            return 1
        n = len(re.findall(r"[aeiouy]+", w))
        if n > 1:
            if w.endswith("e") and not w.endswith(("le", "ee", "ie", "ye")):
                n -= 1
            elif w.endswith("ed") and not w.endswith(("ted", "ded")):
                n -= 1
            elif w.endswith("es") and not w.endswith(("ses", "zes", "ces", "ges", "xes", "shes", "ches")):
                n -= 1
        return max(1, n)

    def _raw(self, text: str) -> float:
        if not text:
            return 0.0
        tags = self.TAG_RE.findall(text)
        body = self.TAG_RE.sub(" ", text)
        syllables = sum(self.count_syllables(w) for w in self.WORD_RE.findall(body))
        if syllables == 0 and not tags:
            return 0.0
        t = syllables / self.sps
        t += 0.45 * body.count("...")
        body = body.replace("...", " ")
        t += 0.34 * len(re.findall(r"[.!?]+[\"')\]]*(?=\s|$)", body))
        t += 0.14 * body.count(",")
        t += 0.22 * (body.count(";") + body.count(":"))
        t += 0.25 * body.count("--")
        t += 0.5 * sum(1 for g in tags if g.lower().startswith(self.NONVERBAL))
        return t

    def estimate(self, text: str) -> float:
        return self._raw(text) * self.scale

    def calibrate(self, samples: Iterable[Tuple[str, float]]) -> float:
        """Fit `scale` from (text, measured_seconds) pairs (median ratio)."""
        base = DurationEstimator(self.sps, 1.0)
        ratios = []
        for text, seconds in samples:
            raw = base._raw(text)
            if raw > 0 and seconds > 0:
                ratios.append(seconds / raw)
        if ratios:
            self.scale = statistics.median(ratios)
        return self.scale


# =============================================================================
# Sentence utilities
# =============================================================================

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "etc", "gen",
    "col", "capt", "lt", "sgt", "cmdr", "rev", "hon", "fig", "approx", "inc",
    "ltd", "co", "e.g", "i.e",
}
_SENT_END = re.compile(r"([.!?]+[\"')\]]*)(\s+)")


def sentence_spans(text: str) -> List[Tuple[int, int]]:
    """(start, end) spans of sentences in `text`, abbreviation/initial safe."""
    spans: List[Tuple[int, int]] = []
    start = 0
    for m in _SENT_END.finditer(text):
        punct = m.group(1)
        before = text[start:m.start(1)]
        if punct.startswith(".") and not punct.startswith(".."):
            last = re.search(r"([A-Za-z.]+)$", before)
            if last and last.group(1).lower().strip(".") in _ABBREVIATIONS:
                continue
            if re.search(r"(?:^|\s)[A-HJ-Z]$", before):      # initials: "J. K. Rowling"
                continue
        nxt = text[m.end():m.end() + 1]
        if nxt and nxt.islower():                             # "e.g. something" / ellipsis continuation
            continue
        spans.append((start, m.end(1)))
        start = m.end()
    spans.append((start, len(text)))

    out = []
    for s, e in spans:
        seg = text[s:e]
        if seg.strip():
            out.append((s + len(seg) - len(seg.lstrip()), e - (len(seg) - len(seg.rstrip()))))
    return out


def split_sentences(text: str) -> List[str]:
    return [text[s:e] for s, e in sentence_spans(text)]


# =============================================================================
# Character registry (spaCy independent -> unit-testable)
# =============================================================================

class CharacterRegistry:
    """Characters, aliases, genders and a position index of every mention."""

    def __init__(self, known_characters: Optional[Dict[str, dict]] = None):
        self.known_characters = known_characters or {}
        self.characters: Dict[str, dict] = {}
        self.aliases: Dict[str, str] = {}
        self.gender_detector = None
        self.has_coref = False
        self.coref_votes: Dict[str, List[float]] = {}
        self.text = ""
        self.mentions: Dict[str, List[int]] = {}
        self._all_mentions: List[Tuple[int, int, str]] = []

    # ---- registration / lookup ------------------------------------------------
    def add_character(self, name: str, gender: str = "unknown", aliases: Sequence[str] = (),
                      mentions: int = 0, locked: bool = False) -> None:
        if name in self.characters:
            self.characters[name]["mentions"] += mentions
            if locked:
                self.characters[name].update(gender=gender, locked=True)
        else:
            self.characters[name] = {"gender": gender, "mentions": mentions, "locked": locked}
        self.aliases[name] = name
        for a in aliases:
            self.aliases[a] = name

    def lookup(self, name: str) -> Optional[str]:
        """Exact (case-insensitive / token-wise) alias lookup. None if unknown."""
        if not name:
            return None
        name = name.strip().strip(".,;:!?\"'")
        if name in self.aliases:
            return self.aliases[name]
        low = name.lower()
        for alias, canon in self.aliases.items():
            if alias.lower() == low:
                return canon
        tokens = [t.strip(".,'\"") for t in name.split()]
        if len(tokens) > 1:
            for t in tokens:
                if t and t.lower().strip(".") not in ALL_TITLES and t in self.aliases:
                    return self.aliases[t]
        return None

    def resolve_name(self, name: str) -> str:
        return self.lookup(name) or name

    def get_all_characters(self) -> Dict[str, dict]:
        return self.characters

    # ---- mention index ---------------------------------------------------------
    def build_mention_index(self, text: str) -> None:
        self.text = text
        self.mentions = {c: [] for c in self.characters}
        self._all_mentions = []
        names = [a for a in self.aliases if re.search(r"\w$", a)]
        if not names:
            return
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?!\w)")
        for m in pattern.finditer(text):
            canon = self.aliases[m.group(0)]
            self.mentions[canon].append(m.start())
            self._all_mentions.append((m.start(), m.end(), canon))

    def last_mention_before(self, name: str, offset: int) -> int:
        pos = self.mentions.get(name)
        if not pos:
            return -1
        k = bisect.bisect_left(pos, offset) - 1
        return pos[k] if k >= 0 else -1

    def next_mentioned(self, names: Sequence[str], offset: int, window: int = 1200) -> Optional[str]:
        """The first of `names` mentioned after `offset` (within `window` characters)."""
        best, best_pos = None, None
        for n in names:
            pos = self.mentions.get(n) or []
            k = bisect.bisect_right(pos, offset)
            if k < len(pos) and pos[k] - offset <= window and (best_pos is None or pos[k] < best_pos):
                best, best_pos = n, pos[k]
        return best

    def most_recent(self, names: Sequence[str], offset: int, window: int = 1500) -> Optional[str]:
        best, best_pos = None, -1
        for n in names:
            p = self.last_mention_before(n, offset)
            if p > best_pos and offset - p <= window:
                best, best_pos = n, p
        return best

    # ---- pronouns ----------------------------------------------------------------
    def candidates_for_pronoun(self, pronoun: str) -> List[str]:
        p = pronoun.lower()
        if p in ("he", "him", "his"):
            want = {"male"}
        elif p in ("she", "her", "hers"):
            want = {"female"}
        elif p == "it":
            want = {"neutral"}
        else:  # they
            return [n for n, i in self.characters.items() if i["gender"] != "neutral"]
        cands = [n for n, i in self.characters.items() if i["gender"] in want]
        if not cands and p != "it":
            cands = [n for n, i in self.characters.items() if i["gender"] == "unknown"]
        return cands

    def coref_resolve(self, pronoun: str, offset: int) -> Optional[str]:
        """Hook: overridden by SpacyProcessor when coreferee is available."""
        return None

    def resolve_pronoun(self, pronoun: str, char_offset: int = -1) -> str:
        """Context-free pronoun resolution (coref -> gender -> recency)."""
        cands = self.candidates_for_pronoun(pronoun)
        if not cands:
            return "unknown"
        if char_offset >= 0:
            c = self.coref_resolve(pronoun, char_offset)
            if c in cands:
                return c
        if len(cands) == 1:
            return cands[0]
        if char_offset >= 0:
            best = self.most_recent(cands, char_offset)
            if best:
                return best
        return "unknown"

    # ---- gender inference ----------------------------------------------------------
    @staticmethod
    def _first_name(name: str) -> str:
        tokens = [t.strip(".") for t in name.split()]
        for t in tokens:
            if t.lower() not in ALL_TITLES:
                return t
        return tokens[0] if tokens else name

    def _pronoun_votes(self) -> Dict[str, List[float]]:
        votes: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
        text, ms = self.text, self._all_mentions
        for idx, (s, e, canon) in enumerate(ms):
            limit = ms[idx + 1][0] if idx + 1 < len(ms) else len(text)
            window = text[e:min(e + 90, limit)]
            if window.startswith("'s"):
                continue
            cut = re.search(r"[.!?\"\n]", window)
            if cut:
                window = window[:cut.start()]
            m = GENDER_PRONOUN_RE.search(window)
            if m:
                w = m.group(1).lower()
                weight = GENDER_PRONOUN_WEIGHTS[w]
                if w in ("he", "his", "himself", "him"):
                    votes[canon][0] += weight
                else:
                    votes[canon][1] += weight
        return votes

    def infer_genders(self, text: Optional[str] = None) -> None:
        if text is not None and text is not self.text:
            self.text = text
        ctx_votes = self._pronoun_votes()
        for name, info in self.characters.items():
            if info.get("locked"):
                continue
            he = she = 0.0
            tokens = {t.strip(".").lower() for t in name.split()}
            if tokens & MALE_TITLES:
                he += 4
            elif tokens & FEMALE_TITLES:
                she += 4

            first = self._first_name(name)
            if self.gender_detector:
                guess = self.gender_detector.get_gender(first.capitalize())
                if guess == "male":
                    he += 3
                elif guess == "female":
                    she += 3
                elif guess == "mostly_male":
                    he += 2
                elif guess == "mostly_female":
                    she += 2
            if first.lower() in MALE_NAMES:
                he += 3
            elif first.lower() in FEMALE_NAMES:
                she += 3

            he += ctx_votes[name][0] if name in ctx_votes else 0
            she += ctx_votes[name][1] if name in ctx_votes else 0
            ch, cs = self.coref_votes.get(name, (0, 0))
            he += ch
            she += cs

            if he - she >= 1:
                info["gender"] = "male"
            elif she - he >= 1:
                info["gender"] = "female"
            else:
                info["gender"] = "unknown"
        print(f"Character genders: {[(n, c['gender']) for n, c in self.characters.items()]}")


# =============================================================================
# spaCy processing
# =============================================================================

class SpacyProcessor(CharacterRegistry):
    """spaCy NER (+ optional coreferee / gender-guesser) feeding the registry."""

    def __init__(self, model_name: str = "en_core_web_sm",
                 known_characters: Optional[Dict[str, dict]] = None):
        super().__init__(known_characters)
        try:
            import spacy
        except ImportError:
            raise ImportError("spaCy not installed. Install with: pip install spacy")

        print(f"Loading spaCy model: {model_name}")
        try:
            self.nlp = spacy.load(model_name)
        except Exception as e:
            print(f"Model {model_name} issue: {e}. Attempting download...")
            subprocess.run([sys.executable, "-m", "spacy", "download", model_name])
            self.nlp = spacy.load(model_name)

        try:
            import coreferee  # noqa: F401
            if "coreferee" not in self.nlp.pipe_names:
                self.nlp.add_pipe("coreferee")
            self.has_coref = True
            print("✓ Coreference resolution enabled")
        except ImportError:
            print("⚠ coreferee not installed. Install for better pronoun resolution:")
            print("  pip install coreferee && python -m coreferee install en")
        except Exception as e:
            print(f"⚠ Could not load coreferee: {e}")

        try:
            from gender_guesser.detector import Detector
            self.gender_detector = Detector()
            print("✓ Gender guesser enabled")
        except ImportError:
            print("⚠ gender-guesser not installed. Using heuristics.")
            print("  pip install gender-guesser")

        self.doc = None

    # ---- main entry ----------------------------------------------------------------
    def process_text(self, text: str):
        print("Processing text with spaCy...")
        if len(text) + 1000 > self.nlp.max_length:
            self.nlp.max_length = len(text) + 1000
        self.doc = self.nlp(text)
        self._extract_characters()
        self.build_mention_index(text)
        self.coref_votes = self._compute_coref_votes()
        self.infer_genders(text)
        return self.doc

    # ---- characters ----------------------------------------------------------------
    @staticmethod
    def _clean_name(raw: str) -> Optional[str]:
        name = re.sub(r"\s+", " ", raw.strip().replace("\n", " "))
        name = re.sub(r"(?:'s|’s)$", "", name)
        name = re.sub(r"^(?:the|a|an)\s+", "", name, flags=re.I).strip(" ,.;:!?\"'-")
        if len(name) < 2 or name.isupper() or not name[0].isupper():
            return None
        if any(ch.isdigit() for ch in name) or name in STOP_NAMES:
            return None
        return name

    def _extract_characters(self) -> None:
        self.characters, self.aliases = {}, {}
        text = self.doc.text

        # Configured characters first (e.g. an AI called Rho)
        for name, cfg in self.known_characters.items():
            aliases = list(cfg.get("aliases", []))
            alt = "|".join(re.escape(a) for a in [name] + aliases)
            if re.search(rf"(?<!\w)(?:{alt})(?!\w)", text):
                self.add_character(name, cfg.get("gender", "unknown"), aliases,
                                   mentions=5, locked="gender" in cfg)

        counts: Counter = Counter()

        for ent in self.doc.ents:
            if ent.label_ == "PERSON":
                cleaned = self._clean_name(ent.text)
                if cleaned:
                    counts[cleaned] += 1
        for name in list(counts):
            # a one-word "name" that only ever appears as a whole line ("Steady.") is not a person
            if len(name.split()) == 1:
                hits = list(re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text))
                if hits and all(re.fullmatch(rf"\W*{re.escape(name)}\W*",
                                             text[text.rfind("\n", 0, h.start()) + 1:
                                                  (text.find("\n", h.end()) + 1 or len(text) + 1) - 1])
                                for h in hits):
                    del counts[name]
        for name, n in self._people_by_syntax(set(counts)).items():
            counts[name] += n

        # longest names first so canonical (full) names exist before their parts
        for name in sorted(counts, key=lambda n: (-len(n.split()), -len(n), n)):
            if name in self.aliases:
                self.characters[self.aliases[name]]["mentions"] += counts[name]
                continue
            parts = [p.strip(".") for p in name.split()]
            if len(parts) == 1:
                matches = [c for c in self.characters
                           if parts[0] in [p.strip(".") for p in c.split()] and c != name]
                if matches:
                    canon = max(matches, key=lambda c: self.characters[c]["mentions"])
                    self.aliases[name] = canon
                    self.characters[canon]["mentions"] += counts[name]
                    continue
            self.add_character(name, mentions=counts[name])

        print(f"Found {len(self.characters)} characters: {list(self.characters.keys())}")

    def _people_by_syntax(self, known: set) -> Dict[str, int]:
        """
        Small spaCy models often tag first names as ORG/GPE ("Marcus" -> ORG). Recover them
        from how they are used: a proper noun that is the subject of a speech verb
        ("Marcus finally said", "said Marcus") is a person; so is one that is the subject of
        human actions (looked, hesitated, entered...) at least twice.
        Returns {name: mention count}.
        """
        speech, action = Counter(), Counter()
        for tok in self.doc:
            if tok.pos_ != "PROPN" or tok.ent_type_ == "PERSON" or tok.dep_ not in ("nsubj", "nsubjpass"):
                continue
            # include compound first names: "Marcus Chen"
            parts = [t for t in tok.children if t.dep_ == "compound" and t.i < tok.i and t.pos_ == "PROPN"] + [tok]
            name = self._clean_name(" ".join(t.text for t in parts))
            if not name or name in known or name.lower() in ALL_TITLES:
                continue
            head = tok.head
            if head.text.lower() in ATTRIBUTION_VERBS_SET or head.lemma_.lower() in SPEECH_LEMMAS:
                speech[name] += 1
            elif head.lemma_.lower() in HUMAN_ACTION_LEMMAS:
                action[name] += 1
        found = {}
        for name in set(speech) | set(action):
            first = name.split()[0].lower()
            if speech[name] >= 1 or action[name] >= 2 or (action[name] >= 1 and first in MALE_NAMES | FEMALE_NAMES):
                found[name] = len(re.findall(rf"(?<!\w){re.escape(name)}(?!\w)", self.doc.text))
        if found:
            print(f"Recovered by syntax (NER missed): {sorted(found)}")
        return found

    # ---- coreferee helpers ---------------------------------------------------------
    def _compute_coref_votes(self) -> Dict[str, List[float]]:
        votes: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
        if not (self.has_coref and self.doc is not None):
            return votes
        try:
            for chain in self.doc._.coref_chains:
                texts = []
                for mention in chain:
                    idxs = list(getattr(mention, "token_indexes", mention))
                    texts.append(self.doc[idxs[0]:idxs[-1] + 1].text)
                canon = next((self.lookup(t) for t in texts if self.lookup(t)), None)
                if not canon:
                    continue
                for t in texts:
                    tl = t.lower()
                    if tl in ("he", "him", "his"):
                        votes[canon][0] += 1
                    elif tl in ("she", "her", "hers"):
                        votes[canon][1] += 1
        except Exception:
            pass
        return votes

    def _token_at(self, offset: int, word: str):
        try:
            span = self.doc.char_span(offset, offset + len(word), alignment_mode="expand")
            return span[0] if span else None
        except Exception:
            return None

    def coref_resolve(self, pronoun: str, offset: int) -> Optional[str]:
        if not (self.has_coref and self.doc is not None and offset >= 0):
            return None
        token = self._token_at(offset, pronoun)
        if token is None:
            return None
        try:
            resolved = self.doc._.coref_chains.resolve(token)
            for tok in resolved or []:
                name = self.lookup(tok.text)
                if name:
                    return name
        except Exception:
            pass
        try:
            for chain in token._.coref_chains:
                for mention in chain:
                    idxs = list(getattr(mention, "token_indexes", mention))
                    name = self.lookup(self.doc[idxs[0]:idxs[-1] + 1].text)
                    if name:
                        return name
        except Exception:
            pass
        return None


# =============================================================================
# Speaker attribution
# =============================================================================

class SpeakerAttributor:
    """
    Decides who speaks each quote. Priority:

      1. carry          paragraph continues an unclosed quote ("...\\n\\n"...")
      2. continuation   quote split by a tag:  "I think," said Marcus, "that..."
      3. post tag       "...," Marcus said / said Marcus / she asked
      4. pre tag        Marcus turned and said, "..."
      5. pre beat       Marcus shrugged. "..."
      6. post beat      "..." Marcus shrugged.
      7. fallback       same paragraph -> same speaker, new paragraph -> turn taking
    """

    def __init__(self, registry: CharacterRegistry):
        self.reg = registry
        self.reset_scene()
        self._compile()

    # ---- state ------------------------------------------------------------------
    def reset_scene(self) -> None:
        self.scene_speakers: List[str] = []
        self.last_speaker: Optional[str] = None
        self.last_para = -1
        self.carry: Optional[str] = None
        self._carry_active: Optional[str] = None
        self._last_assigned = "unknown"
        self._consumed: Dict[int, int] = {}
        self._para_segments: List[dict] = []
        self._para_idx = -10
        self.prev_beat = None

    def begin_paragraph(self, segments: List[dict], para_idx: int = -1) -> None:
        # remember who acted in the previous paragraph if it was pure narration:
        #   Marcus entered.  /  "You should see this."   -> Marcus
        self.prev_beat = None
        prev = self._para_segments
        if prev and all(sg["type"] == "narration" for sg in prev) and para_idx == self._para_idx + 1:
            nar = prev[-1]
            spans = sentence_spans(nar["text"])
            if spans:
                s, e = spans[-1]
                m = self.beat_re.match(nar["text"][s:e]) or self.actor_re.search(nar["text"][s:e])
                if m:
                    self.prev_beat = (m.group("who"), nar["start"] + s + m.start("who"), nar["text"][s:e])
        self._para_segments, self._para_idx = segments, para_idx
        starts_with_quote = bool(segments) and segments[0]["type"] == "dialogue"
        self._carry_active = self.carry if starts_with_quote else None
        self.carry = None

    def _touch(self, speaker: str, para_idx: int) -> None:
        if speaker in self.scene_speakers:
            self.scene_speakers.remove(speaker)
        self.scene_speakers.append(speaker)
        del self.scene_speakers[:-6]
        self.last_speaker, self.last_para = speaker, para_idx

    # ---- regexes ----------------------------------------------------------------
    def _compile(self) -> None:
        reg = self.reg
        names = sorted((a for a in reg.aliases if re.search(r"\w$", a)), key=len, reverse=True)
        name_alt = "|".join(re.escape(n) for n in names)
        neutral = any(i["gender"] == "neutral" for i in reg.characters.values())
        pron = "he|she|they|it" if neutral else "he|she|they"
        roles = "|".join(sorted((re.escape(r) for r in ROLE_NOUNS), key=len, reverse=True))
        role = rf"(?i:{_ROLE_DET}\s+(?:[a-z-]+\s+){{0,2}}?(?:{roles}))"
        self.role_re = re.compile(rf"(?i:{_ROLE_DET})\s+(?:(?P<adj>[a-z-]+)\s+){{0,2}}?(?P<role>{roles})$", re.I)
        parts = ([f"(?:{name_alt})"] if name_alt else []) + [role, f"(?i:{pron})"]
        who = "(?:" + "|".join(parts) + ")"
        verbs = "|".join(ATTRIBUTION_VERBS)
        thoughts = "|".join(THOUGHT_VERBS)
        adv = r"(?:(?:\w+ly|then|also|just|still|only)\s+)*"

        self.who_re = re.compile(rf"(?<!\w)(?P<who>{who})(?!\w)")
        # an actor anywhere in a beat: "Across the room, her colleague Marcus looked up"
        actor_who = "(?:" + "|".join(([f"(?:{name_alt})"] if name_alt else []) + [role, "(?i:he|she|they)"]) + ")"
        irregular = "was|had|sat|stood|took|felt|knew|saw|ran|came|went|got|gave|made|held|kept|left|"                     "put|set|shook|spoke|thought|began|drew|fell|found|froze|bit|hid|lay|led|rose|swore|wore|did"
        self.actor_re = re.compile(
            rf"(?<!\w)(?P<who>{actor_who})(?!\w)\s+{adv}(?:[a-z]{{2,}}(?:ed|s)|{irregular})\b")
        self.beat_re = re.compile(rf"\s*(?P<who>{who})(?!\w)")
        self.sv_re = re.compile(rf"(?<!\w)(?P<who>{who})(?!\w)\s+{adv}(?i:{verbs})\b")
        self.vs_re = re.compile(rf"\b(?i:{verbs})\b\s+{adv}(?P<who>{who})(?!\w)")
        self.end_verb_re = re.compile(rf"\b(?i:{verbs})\b(?:\s+[\w'-]+){{0,4}}\s*[,:]?\s*$")
        self.thought_re = re.compile(
            rf"(?P<punct>[,?!])\s+(?P<who>{who}|I)(?!\w)\s+(?i:{thoughts})\b")

    # ---- helpers ----------------------------------------------------------------
    def _resolve_pronoun(self, pron: str, offset: int, para_idx: int) -> str:
        reg = self.reg
        cands = reg.candidates_for_pronoun(pron)
        if not cands:
            return "unknown"
        coref = reg.coref_resolve(pron, offset)
        if coref in cands:
            return coref
        if len(cands) == 1:
            return cands[0]
        pool = cands
        if para_idx != self.last_para and self.last_speaker in pool:     # new paragraph -> other voice
            others = [c for c in pool if c != self.last_speaker]
            prefer = [c for c in others if c in self.scene_speakers or reg.most_recent([c], offset, 600)]
            if prefer:
                pool = prefer
        best = reg.most_recent(pool, offset)
        if best:
            return best
        for s in reversed(self.scene_speakers):
            if s in pool:
                return s
        # "You should go home," he said.  ...  Marcus looked toward the stars.  -> introduced later
        return reg.next_mentioned(pool, offset) or "unknown"

    def _speaker_from(self, who: str, offset: int, para_idx: int) -> str:
        w = who.strip()
        if w.lower() in ("he", "she", "they", "it"):
            return self._resolve_pronoun(w, offset, para_idx)
        m = self.role_re.fullmatch(w)
        if m:                                   # "one senator" -> a character called "Senator"
            role = m.group("role").lower()
            name = self.reg.lookup(role.title()) or role.title()
            if name not in self.reg.characters:
                self.reg.add_character(name, ROLE_GENDER.get(role, "unknown"), aliases=[role.title()], mentions=1)
            else:
                self.reg.characters[name]["mentions"] += 1
            return name
        return self.reg.resolve_name(w)

    # ---- rules ------------------------------------------------------------------
    def _try_continuation(self, seg, prev_n, prev_q) -> Optional[Attribution]:
        if not (prev_n and prev_q) or self._last_assigned == "unknown":
            return None
        nar = prev_n["text"].strip()
        mid_sentence = prev_q["inner"].endswith(",") or seg["inner"][:1].islower()
        if mid_sentence and len(nar.split()) <= 12 and not re.search(r"[.!?]", nar.rstrip(" ,:")):
            return Attribution(self._last_assigned, nar, "continuation")
        return None

    def _try_post_tag(self, seg, next_n, next_q, para_idx) -> Optional[Attribution]:
        if not next_n:
            return None
        nar = next_n["text"]
        spans = sentence_spans(nar)
        if not spans:
            return None
        s0, e0 = spans[0]
        clause = nar[s0:e0]
        # "Hello." Liora said, "Hi."  -> the tag belongs to the NEXT quote
        lead_in = (next_q is not None and bool(re.search(r"[,:]\s*$", nar))
                   and not seg["inner"].rstrip().endswith(","))
        candidates = []
        for rx, is_vs in ((self.sv_re, False), (self.vs_re, True)):
            m = rx.search(clause)
            if m and (is_vs or not lead_in):
                candidates.append(m)
        if not candidates:
            return None
        m = min(candidates, key=lambda x: x.start("who"))
        speaker = self._speaker_from(m.group("who"), next_n["start"] + s0 + m.start("who"), para_idx)
        if speaker == "unknown":
            return None
        self._consumed[next_n["start"]] = 1
        return Attribution(speaker, clause, "post")

    def _try_pre_tag(self, prev_n, para_idx) -> Optional[Attribution]:
        if not prev_n:
            return None
        nar = prev_n["text"]
        spans = sentence_spans(nar)
        if not spans or self._consumed.get(prev_n["start"], 0) >= len(spans):
            return None
        s1, e1 = spans[-1]
        clause = nar[s1:e1]
        if not self.end_verb_re.search(clause):
            return None
        m = self.who_re.search(clause)
        if not m:
            return None
        speaker = self._speaker_from(m.group("who"), prev_n["start"] + s1 + m.start("who"), para_idx)
        return Attribution(speaker, clause, "pre") if speaker != "unknown" else None

    def _try_beat(self, nar_seg, which: str, para_idx) -> Optional[Attribution]:
        if not nar_seg:
            return None
        nar = nar_seg["text"]
        spans = sentence_spans(nar)
        if not spans:
            return None
        if which == "pre":
            if self._consumed.get(nar_seg["start"], 0) >= len(spans):
                return None
            s, e = spans[-1]
        else:
            s, e = spans[0]
        clause = nar[s:e]
        m = self.beat_re.match(clause) or self.actor_re.search(clause)
        if not m:
            return None
        speaker = self._speaker_from(m.group("who"), nar_seg["start"] + s + m.start("who"), para_idx)
        if speaker == "unknown":
            return None
        if which == "post":
            self._consumed[nar_seg["start"]] = 1
        return Attribution(speaker, clause, f"{which}-beat")

    def _try_prev_paragraph(self, k: int, para_idx: int) -> Optional[Attribution]:
        if k != 0 or not self.prev_beat:
            return None
        who, offset, clause = self.prev_beat
        self.prev_beat = None                 # only the first quote of the paragraph
        speaker = self._speaker_from(who, offset, para_idx)
        return Attribution(speaker, clause, "prev-paragraph-beat") if speaker != "unknown" else None

    def _fallback(self, para_idx: int) -> Attribution:
        ss = self.scene_speakers
        if not ss:
            return Attribution("unknown", "", "none")
        if para_idx == self.last_para and self.last_speaker:
            return Attribution(self.last_speaker, "", "same-paragraph")
        if len(ss) >= 2:
            others = [s for s in reversed(ss) if s != self.last_speaker]
            if others:
                return Attribution(others[0], "", "turn-taking")
        return Attribution(ss[-1], "", "repeat")

    # ---- public -----------------------------------------------------------------
    def attribute(self, segs: List[dict], k: int, para_idx: int) -> Attribution:
        seg = segs[k]
        prev_n = segs[k - 1] if k >= 1 and segs[k - 1]["type"] == "narration" else None
        next_n = segs[k + 1] if k + 1 < len(segs) and segs[k + 1]["type"] == "narration" else None
        prev_q = segs[k - 2] if prev_n is not None and k >= 2 and segs[k - 2]["type"] == "dialogue" else None
        next_q = segs[k + 2] if next_n is not None and k + 2 < len(segs) and segs[k + 2]["type"] == "dialogue" else None

        res: Optional[Attribution] = None
        if k == 0 and self._carry_active:
            res = Attribution(self._carry_active, "", "carry")
        res = res or self._try_continuation(seg, prev_n, prev_q)
        res = res or self._try_post_tag(seg, next_n, next_q, para_idx)
        res = res or self._try_pre_tag(prev_n, para_idx)
        res = res or self._try_beat(prev_n, "pre", para_idx)
        res = res or self._try_beat(next_n, "post", para_idx)
        res = res or self._try_prev_paragraph(k, para_idx)
        res = res or self._fallback(para_idx)

        self._last_assigned = res.speaker
        if res.speaker != "unknown":
            self._touch(res.speaker, para_idx)
        self.carry = res.speaker if (not seg.get("closed", True) and res.speaker != "unknown") else None
        return res


# =============================================================================
# Expression cues + emotion
# =============================================================================

class ExpressionTagger:
    """Rule-based delivery cues taken from the attribution clause of a quote."""

    ONE_SHOT = {"[laugh]", "[sigh]", "[gasp]", "[clears throat]", "[smirk]"}   # first piece only

    PATTERNS = [
        (r"\blaugh(?:s|ed|ing|ter)?\b|\bchuckl\w*|\bgiggl\w*|\bsnicker\w*", "[laugh]"),
        (r"\bsigh(?:s|ed|ing)?\b", "[sigh]"),
        (r"\bsmirk\w*|\bgrin(?:s|ned|ning)?\b", "[smirk]"),
        (r"\bsobb?(?:s|ed|ing)?\b|\bcried\b|\bcrying\b|\bweep\w*|\bwept\b|\bsniffl\w*", "[crying]"),
        (r"\bgasp\w*", "[gasp]"),
        (r"\bmurmur\w*|\bmutter\w*", "[murmur]"),
        (r"\bclear(?:s|ed|ing)\s+(?:his|her|their|its)\s+throat", "[clears throat]"),
        (r"\bwhisper\w*", "[whisper]"),
        (r"\bshout\w*|\byell(?:s|ed|ing)?\b|\bscream\w*|\bholler\w*|\bbellow\w*", "[shout]"),
        (r"\bmumbl\w*", "[mumble]"),
        (r"\bquietly\b|\bsoftly\b|\bfaintly\b", "[quiet]"),
        (r"\bloudly\b|\bboomed\b|\broared\b", "[loud]"),
        (r"\bquickly\b|\brushed\b|\bhurried\b|\bhastily\b", "[fast]"),
        (r"\bslowly\b|\bhaltingly\b|\bdragged\b", "[slow]"),
        (r"\bsarcastic\w*|\bdryly\b|\bironic\w*|\bsardonic\w*", "[sarcastic]"),
        (r"\bexcited\w*|\beager\w*|\benthusiastic\w*", "[excited]"),
    ]

    def __init__(self):
        self._compiled = [(re.compile(p, re.I), tag) for p, tag in self.PATTERNS]

    def detect(self, dialogue: str, clause: str = "", limit: int = 3) -> List[str]:
        tags: List[str] = []
        if clause:
            for rx, tag in self._compiled:
                if tag not in tags and rx.search(clause):
                    tags.append(tag)
        if "[shout]" not in tags and "!" in dialogue and re.search(r"\b[A-Z]{3,}\b", dialogue):
            tags.append("[shout]")
        return tags[:limit]


class EmotionDetector:
    """Transformer-based emotion classifier -> expression tags (batched)."""

    def __init__(self, model_name: str = "j-hartmann/emotion-english-distilroberta-base",
                 device: int = -1):
        os.environ["USE_TF"] = "0"
        os.environ["USE_TORCH"] = "1"
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        os.environ["TRANSFORMERS_NO_TF"] = "1"
        try:
            import transformers
            transformers.logging.set_verbosity_error()
            from transformers import pipeline
        except ImportError:
            raise ImportError("Transformers not installed. Install with: pip install transformers torch")

        print(f"Loading emotion detection model: {model_name}")
        self.classifier = pipeline("text-classification", model=model_name, top_k=None, device=device)
        print("✓ Emotion detection ready")

        self.emotion_to_tag = {
            "anger": "[angry]", "disgust": "[disgusted]", "fear": "[fearful]",
            "joy": "[happy]", "neutral": None, "sadness": "[sad]", "surprise": "[surprised]",
        }

    def _tag_from_scores(self, scores, threshold: float) -> Optional[str]:
        if isinstance(scores, dict):
            scores = [scores]
        if not scores:
            return None
        top = max(scores, key=lambda x: x["score"])
        if top["score"] < threshold:
            return None
        tag = self.emotion_to_tag.get(top["label"])
        if not tag:
            return None
        if top["score"] > 0.85:
            return tag.replace("]", ":high]")
        if top["score"] < 0.55:
            return tag.replace("]", ":low]")
        return tag

    def detect_emotion(self, text: str, threshold: float = 0.4) -> Optional[str]:
        return self.detect_emotions_batch([text], threshold)[0]

    def detect_emotions_batch(self, texts: Sequence[str], threshold: float = 0.45,
                              batch_size: int = 16) -> List[Optional[str]]:
        results: List[Optional[str]] = [None] * len(texts)
        idx = [i for i, t in enumerate(texts) if t and len(t.strip()) >= 5]
        if not idx:
            return results
        payload = [texts[i][:500] for i in idx]
        try:
            try:
                outs = self.classifier(payload, batch_size=batch_size, truncation=True)
            except TypeError:
                outs = self.classifier(payload, batch_size=batch_size)
        except Exception as e:
            print(f"⚠ Emotion batch failed ({e}); falling back to one-by-one")
            outs = []
            for p in payload:
                try:
                    outs.append(self.classifier(p)[0])
                except Exception:
                    outs.append([])
        for i, out in zip(idx, outs):
            results[i] = self._tag_from_scores(out, threshold)
        return results


# =============================================================================
# Quote parser
# =============================================================================

class AdvancedTextParser:
    """Splits a paragraph into narration / dialogue segments (absolute offsets)."""

    _ELISION = re.compile(r"(?:em|til|tis|twas|cause|round|bout|nother)\b", re.I)

    def parse(self, text: str, base_offset: int = 0) -> List[dict]:
        segments: List[dict] = []
        n, i, seg_start, quote = len(text), 0, 0, None

        while i < n:
            ch = text[i]
            if quote is None:
                if ch in "\"'" and self._is_opening(text, i):
                    skip = self._scare_quote_end(text, i)
                    if skip:                       # short quoted term inside narration
                        i = skip
                        continue
                    if i > seg_start:
                        self._add(segments, text, seg_start, i, "narration", base_offset)
                    quote, seg_start = ch, i
            elif ch == quote and self._is_closing(text, i, quote):
                self._add(segments, text, seg_start, i + 1, "dialogue", base_offset, closed=True)
                quote, seg_start = None, i + 1
            i += 1

        if seg_start < n:
            tail = text[seg_start:]
            if quote is not None and len(tail.split()) >= 3:
                # Multi-paragraph dialogue: opening quote, no closing quote
                self._add(segments, text, seg_start, n, "dialogue", base_offset, closed=False)
            elif quote is not None:               # stray quote mark
                self._add(segments, text, seg_start + 1, n, "narration", base_offset)
            else:
                self._add(segments, text, seg_start, n, "narration", base_offset)
        return [s for s in segments if s["text"].strip()]

    @staticmethod
    def _add(segments, text, a, b, kind, base, closed=True):
        raw = text[a:b]
        seg = {"text": raw, "type": kind, "start": base + a, "end": base + b}
        if kind == "dialogue":
            inner = raw[1:-1] if closed else raw[1:]
            seg.update(inner=inner.strip(), closed=closed)
        segments.append(seg)

    def _is_opening(self, text: str, i: int) -> bool:
        ch = text[i]
        prev = text[i - 1] if i > 0 else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if not nxt or nxt.isspace():
            return False
        if ch == '"':
            return not prev.isdigit()                     # 5" = inches
        # single quote: not an apostrophe / elision, and a closing quote must exist
        if prev.isalnum() or nxt.isdigit() or self._ELISION.match(text[i + 1:i + 9]):
            return False
        return self._has_closing_single(text, i)

    def _has_closing_single(self, text: str, i: int) -> bool:
        j = i + 1
        while True:
            j = text.find("'", j)
            if j == -1:
                return False
            if self._is_closing(text, j, "'"):
                return True
            j += 1

    @staticmethod
    def _is_closing(text: str, i: int, q: str) -> bool:
        if q == '"':
            return True
        prev = text[i - 1] if i > 0 else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if prev.isalnum() and nxt.isalnum():             # wasn't, Liora's
            return False
        return not prev.isspace()

    def _scare_quote_end(self, text: str, i: int) -> int:
        """Index after a short mid-sentence quoted term ("the 'experts' arrived"), else 0."""
        q = text[i]
        j = i + 1
        while True:
            j = text.find(q, j)
            if j == -1:
                return 0
            if self._is_closing(text, j, q):
                break
            j += 1
        inner = text[i + 1:j]
        words = inner.split()
        if not words or len(words) > 3 or inner.rstrip()[-1:] in ",.!?;:-":
            return 0
        before = text[:i]
        if not before.endswith(" ") or not before.rstrip()[-1:].isalnum():
            return 0
        return j + 1


# =============================================================================
# Scene detection
# =============================================================================

class SceneDetector:
    """Detects scene breaks, chapter headings and time jumps."""

    _NUM = (r"(?:\d+|[IVXLCDM]+|(?i:one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
            r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
            r"forty|fifty))")

    def __init__(self):
        self.break_re = re.compile(r"^\s*(?:[\*_\-~#=]\s*){3,}$")
        self.chapter_re = re.compile(rf"^\s*(?i:chapter|part|book|section)\s+{self._NUM}\b[^.!?]{{0,60}}$")
        self.named_re = re.compile(r"^\s*(?:prologue|epilogue|interlude|afterword|foreword|preface)\s*$", re.I)
        self.time_jump_re = re.compile(
            r"^(?:Later|Meanwhile|The next (?:day|morning|evening)|That (?:evening|night|morning|afternoon)|"
            r"In the morning|(?:Hours|Days|Weeks|Months|Years) (?:later|passed)|Hours passed)\b", re.I)

    def detect_type(self, text: str) -> Optional[str]:
        t = text.strip()
        if self.break_re.match(t):
            return "scene_break"
        if len(t) <= 90 and (self.chapter_re.match(t) or self.named_re.match(t)):
            return "chapter_heading"
        if len(t) < 100 and '"' not in t and self.time_jump_re.match(t):
            return "time_jump"
        return None


# =============================================================================
# Splitting / packing
# =============================================================================

class SemanticSplitter:
    """
    Splits text that is too long for one chunk.

      1. sentences (abbreviation safe)
      2. sentences that still don't fit are cut at clause boundaries
      3. units are packed into chunks with dynamic programming:
            cost = (1 - load)^2          -> balanced chunk lengths, no orphans
                 + per-chunk overhead     -> fewer TTS calls
                 + w * similarity(cut)    -> prefer cutting at topic shifts
         (similarity needs sentence-transformers; otherwise it is 0)
    """

    PER_CHUNK_COST = 0.12

    _CLAUSE_BREAKS = [
        (re.compile(r"[;:]\s+"), 0.00),
        (re.compile(r"\s--\s"), 0.03),
        (re.compile(r",\s+(?=(?:and|but|or|so|yet|while|when|as|because|although|though|which|who|"
                    r"where|then|until|before|after|if|since)\b)", re.I), 0.06),
        (re.compile(r",\s+"), 0.12),
    ]
    _SPLIT_WORDS = {"and", "but", "or", "so", "yet", "while", "when", "as", "because", "although",
                    "though", "which", "who", "where", "then", "until", "before", "after", "if",
                    "since", "to", "into", "with", "from", "toward", "towards", "through"}

    def __init__(self, estimator: DurationEstimator, model_name: str = "all-MiniLM-L6-v2",
                 use_embeddings: bool = True, semantic_weight: float = 0.35):
        self.est = estimator
        self.model_name = model_name
        self.use_embeddings = use_embeddings
        self.semantic_weight = semantic_weight
        self.model = None
        self._load_failed = False

    # ---- model ------------------------------------------------------------------
    def _get_model(self):
        if not self.use_embeddings or self._load_failed:
            return None
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"Loading semantic model: {self.model_name}")
                self.model = SentenceTransformer(self.model_name)
            except ImportError:
                print("⚠ sentence-transformers not installed. Using length-balanced splitting only.")
                self._load_failed = True
            except Exception as e:
                print(f"⚠ Could not load semantic model: {e}")
                self._load_failed = True
        return self.model

    def _adjacent_similarity(self, units: List[str]) -> List[float]:
        zeros = [0.0] * (len(units) - 1)
        model = self._get_model()
        if model is None:
            return zeros
        try:
            emb = model.encode(units, normalize_embeddings=True, show_progress_bar=False)
            return [float(max(0.0, (emb[i] * emb[i + 1]).sum())) for i in range(len(units) - 1)]
        except Exception as e:
            print(f"⚠ Semantic similarity failed: {e}")
            return zeros

    # ---- public -----------------------------------------------------------------
    def fits(self, text: str, limit: float, max_chars: Optional[int] = None) -> bool:
        return self.est.estimate(text) <= limit and (not max_chars or len(text) <= max_chars)

    def split(self, text: str, limit: float, max_chars: Optional[int] = None) -> List[str]:
        text = text.strip()
        if self.fits(text, limit, max_chars):
            return [text]
        units: List[str] = []
        for sent in split_sentences(text):
            units.extend(self._split_oversized(sent, limit, max_chars))
        if len(units) <= 1:
            return units or [text]
        groups = self._pack(units, self._adjacent_similarity(units), limit, max_chars)
        return [" ".join(g) for g in groups]

    # ---- clause splitting -------------------------------------------------------
    def _split_oversized(self, s: str, limit: float, max_chars: Optional[int]) -> List[str]:
        if self.fits(s, limit, max_chars):
            return [s]
        load = max(self.est.estimate(s) / limit, (len(s) / max_chars) if max_chars else 0.0)
        n_parts = max(2, math.ceil(load))
        cut = self._best_cut(s, 1.0 / n_parts)
        if cut is None:
            return [s]
        left, right = s[:cut].strip(), s[cut:].strip()
        if not left or not right:
            return [s]
        return self._split_oversized(left, limit, max_chars) + self._split_oversized(right, limit, max_chars)

    def _best_cut(self, s: str, frac: float) -> Optional[int]:
        n = len(s)
        cands = []
        for rx, penalty in self._CLAUSE_BREAKS:
            for m in rx.finditer(s):
                pos = m.end()
                if len(s[:pos].split()) < 3 or len(s[pos:].split()) < 3:
                    continue
                cands.append((abs(pos / n - frac) + penalty, pos))
        if cands:
            return min(cands)[1]
        for m in re.finditer(r"\s+", s):             # last resort: a word boundary
            pos = m.end()
            left, right = s[:pos], s[pos:]
            if len(left.split()) < 2 or len(right.split()) < 2:
                continue
            nxt = right.split(None, 1)[0].lower().strip(",.;:")
            cands.append((abs(pos / n - frac) + (0.0 if nxt in self._SPLIT_WORDS else 0.05), pos))
        return min(cands)[1] if cands else None

    # ---- packing ----------------------------------------------------------------
    def _pack(self, units: List[str], sims: List[float], limit: float,
              max_chars: Optional[int]) -> List[List[str]]:
        m = len(units)
        pd, pc = [0.0], [0]
        for u in units:
            pd.append(pd[-1] + self.est.estimate(u))
            pc.append(pc[-1] + len(u) + 1)

        def load(i: int, j: int) -> float:
            ld = (pd[j] - pd[i]) / limit
            if max_chars:
                ld = max(ld, (pc[j] - pc[i] - 1) / max_chars)
            return ld

        best = [math.inf] * (m + 1)
        back = [0] * (m + 1)
        best[0] = 0.0
        for j in range(1, m + 1):
            for i in range(j - 1, -1, -1):
                ld = load(i, j)
                if ld > 1.0 and j - i > 1:
                    break
                cost = (best[i] + (1.0 - min(ld, 1.0)) ** 2 + self.PER_CHUNK_COST
                        + (self.semantic_weight * sims[i - 1] if i > 0 else 0.0))
                if cost < best[j]:
                    best[j], back[j] = cost, i
        groups, j = [], m
        while j > 0:
            groups.append(units[back[j]:j])
            j = back[j]
        return groups[::-1]


# =============================================================================
# Main chunker
# =============================================================================

class MLChunker:
    """
    ML-based text chunker for audiobook TTS generation.

    Args:
        use_emotion:         run the transformer emotion model (adds e.g. [angry] tags)
        max_seconds:         hard audio-length limit of the TTS model (20 for the new model)
        use_semantic:        use sentence-transformers to prefer cuts at topic shifts
        safety_margin:       chunks aim for max_seconds * safety_margin (estimates are heuristic)
        max_chars:           optional additional hard character cap per chunk
        syllables_per_second speech-rate of the estimator (see DurationEstimator.calibrate)
        use_expression_tags  rule-based delivery cues ([whisper], [sigh], ...) - independent of use_emotion
        merge_narration      merge neighbouring short narration chunks up to the limit
        strip_page_numbers   drop lines that consist only of a number
        known_characters     {"Rho": {"gender": "neutral", "aliases": ["AI", "the AI"]}}
    """

    def __init__(self, use_emotion: bool = True, max_seconds: float = 20.0, use_semantic: bool = True,
                 *, safety_margin: float = 0.90, max_chars: Optional[int] = None,
                 syllables_per_second: float = 3.8, use_expression_tags: bool = True,
                 merge_narration: bool = True, strip_page_numbers: bool = True,
                 known_characters: Optional[Dict[str, dict]] = None,
                 spacy_model: str = "en_core_web_sm", emotion_threshold: float = 0.45,
                 emotion_device: int = -1):
        self.max_seconds = float(max_seconds)
        self.limit = self.max_seconds * safety_margin
        self.max_chars = max_chars
        self.use_emotion = use_emotion
        self.use_semantic = use_semantic
        self.merge_narration = merge_narration
        self.strip_page_numbers = strip_page_numbers
        self.known_characters = known_characters
        self.spacy_model = spacy_model
        self.emotion_threshold = emotion_threshold
        self.emotion_device = emotion_device

        self.estimator = DurationEstimator(syllables_per_second)
        self.semantic_splitter = SemanticSplitter(self.estimator, use_embeddings=use_semantic)
        self.scene_detector = SceneDetector()
        self.parser = AdvancedTextParser()
        self.tagger = ExpressionTagger() if use_expression_tags else None

        self.spacy_processor: Optional[CharacterRegistry] = None
        self.attributor: Optional[SpeakerAttributor] = None
        self.emotion: Optional[EmotionDetector] = None
        self.characters: Dict[str, dict] = {}

    # ---- setup --------------------------------------------------------------------
    def calibrate(self, samples: Iterable[Tuple[str, float]]) -> float:
        """Fit the duration estimator to real TTS output: [(text, seconds), ...]."""
        return self.estimator.calibrate(samples)

    def _init_models(self) -> None:
        if self.spacy_processor is None:
            print("\n" + "=" * 50)
            print("Initializing ML models...")
            print("=" * 50)
            self.spacy_processor = SpacyProcessor(self.spacy_model, known_characters=self.known_characters)
        if self.use_emotion and self.emotion is None:
            try:
                self.emotion = EmotionDetector(device=self.emotion_device)
            except Exception as e:
                print(f"⚠ Emotion detector failed: {e}")
                self.use_emotion = False

    # ---- text cleaning ------------------------------------------------------------
    def clean_text(self, text: str) -> str:
        """Clean and normalize text for better TTS."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.strip_page_numbers:
            text = re.sub(r"(?m)^[ \t]*\d{1,4}[ \t]*$\n?", "", text)
        text = re.sub(r"\[\d+\]", "", text)

        # smart quotes -> straight quotes
        text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")

        # make sure headings / scene breaks sit in their own paragraph
        lines = []
        for line in text.split("\n"):
            if self.scene_detector.detect_type(line) in ("scene_break", "chapter_heading"):
                lines.extend(["", line.strip(), ""])
            else:
                lines.append(line)
        text = "\n".join(lines)

        # dashes / ellipses
        text = re.sub(r"\s*[—―]\s*", " -- ", text)
        text = text.replace("–", "-").replace("…", "...")
        text = re.sub(r'(--) (["\'])(?=\s|$|[,.;:!?])', r"\1\2", text)   # "I was just --" -> no gap before the quote

        # missing spaces after punctuation (PDF/OCR)
        text = re.sub(r"([a-z])\.([A-Z])", r"\1. \2", text)
        text = re.sub(r"([a-z])\?([A-Z])", r"\1? \2", text)
        text = re.sub(r"([a-z])!([A-Z])", r"\1! \2", text)
        text = re.sub(r"([a-z]):([A-Z])", r"\1: \2", text)

        # paragraphs: blank line = break, single newline = space
        text = re.sub(r"\n\s*\n", "\x00", text)
        text = text.replace("\n", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = text.replace("\x00 ", "\n\n").replace(" \x00", "\n\n").replace("\x00", "\n\n")
        return text.strip()

    # ---- pipeline -----------------------------------------------------------------
    def chunk_text(self, text: str) -> List[AudioChunk]:
        self._init_models()
        text = self.clean_text(text)
        self.spacy_processor.process_text(text)
        self.characters = self.spacy_processor.get_all_characters()
        self.attributor = SpeakerAttributor(self.spacy_processor)

        units = self._build_units(text)
        self._annotate_expressions(units)

        chunks: List[AudioChunk] = []
        for u in units:
            chunks.extend(self._emit_unit(u))
        if self.merge_narration:
            chunks = self._merge_narration(chunks)
        for i, c in enumerate(chunks):
            c.index = i
            c.est_duration = round(self.estimator.estimate(c.text), 2)
        assign_pauses(chunks)
        genders = {n: i.get("gender", "unknown") for n, i in self.characters.items()}
        assign_delivery(chunks, genders)
        return chunks

    # ---- pass 1: units ------------------------------------------------------------
    def _build_units(self, text: str) -> List[_Unit]:
        units: List[_Unit] = []
        para_idx = -1
        for m in re.finditer(r"[^\n]+", text):
            raw = m.group(0)
            para = raw.strip()
            if not para:
                continue
            para_idx += 1
            start = m.start() + (len(raw) - len(raw.lstrip()))

            scene_type = self.scene_detector.detect_type(para)
            if scene_type:
                if scene_type in ("chapter_heading", "scene_break", "time_jump"):
                    self.attributor.reset_scene()
                units.append(_Unit(para, "narrator", scene_type, para_idx, para_end=True))
                continue
            if self._looks_like_title(para):
                units.append(_Unit(para, "narrator", "title", para_idx, para_end=True))
                continue

            p_units = self._paragraph_units(para, start, para_idx)
            if p_units:
                p_units[-1].para_end = True
            units.extend(p_units)
        return units

    @staticmethod
    def _looks_like_title(para: str) -> bool:
        if len(para) >= 60 or len(para.split()) > 8 or '"' in para:
            return False
        if para.endswith((".", "!", "?", "'", "-", ",", ";", ":")):
            return False
        return para[0].isupper() or para[0].isdigit()

    def _paragraph_units(self, para: str, para_start: int, para_idx: int) -> List[_Unit]:
        segments = self.parser.parse(para, base_offset=para_start)
        self.attributor.begin_paragraph(segments, para_idx)
        units: List[_Unit] = []
        for k, seg in enumerate(segments):
            text = seg["text"].strip()
            if not text:
                continue
            if seg["type"] == "dialogue":
                if not re.search(r"\w", seg["inner"]):
                    continue
                att = self.attributor.attribute(segments, k, para_idx)
                units.append(_Unit(text, att.speaker, "dialogue", para_idx,
                                   inner=seg["inner"], context=att.clause))
            else:
                units.extend(self._narration_units(text, para_idx))
        return units

    def _narration_units(self, text: str, para_idx: int) -> List[_Unit]:
        """
        Splits narrated thoughts out of a narration block:
        'It was dark. The room was cold, he thought. He left.' ->
            narration 'It was dark.' | internal_monologue 'The room was cold.' |
            narration 'he thought. He left.'
        """
        found = False
        units: List[_Unit] = []
        buf: List[str] = []

        def flush():
            if buf:
                units.append(_Unit(" ".join(buf), "narrator", "narration", para_idx))
                buf.clear()

        for s, e in sentence_spans(text):
            sent = text[s:e]
            m = self.attributor.thought_re.search(sent)
            content = sent[:m.start()].strip() if m else ""
            if m and len(content.split()) >= 4:
                found = True
                flush()
                content += m.group("punct") if m.group("punct") in "?!" else "."
                units.append(_Unit(content, "narrator", "internal_monologue", para_idx))
                buf.append(sent[m.start() + 1:].strip())      # "he thought." stays narration
            else:
                buf.append(sent)
        if not found:
            return [_Unit(text, "narrator", "narration", para_idx)]
        flush()
        return units

    # ---- pass 2: tags -------------------------------------------------------------
    def _annotate_expressions(self, units: List[_Unit]) -> None:
        dialogue = [u for u in units if u.kind == "dialogue"]
        if not dialogue:
            return
        emotions: List[Optional[str]] = [None] * len(dialogue)
        if self.use_emotion and self.emotion:
            print(f"Detecting emotion for {len(dialogue)} quotes...")
            emotions = self.emotion.detect_emotions_batch([u.inner for u in dialogue],
                                                          threshold=self.emotion_threshold)
        for u, emo in zip(dialogue, emotions):
            tags = [emo] if emo else []
            if self.tagger:
                tags.extend(t for t in self.tagger.detect(u.inner, u.context) if t not in tags)
            u.tags = tags[:2]

    # ---- pass 3: sizing -----------------------------------------------------------
    def _emit_unit(self, u: _Unit) -> List[AudioChunk]:
        if u.kind in STRUCTURAL_TYPES:
            return [AudioChunk(u.text, "narrator", u.kind, 0, [], 0.0, PAUSE_MS[u.kind], u.para, u.para)]

        oneshot = sum(1 for t in u.tags if t in ExpressionTagger.ONE_SHOT)
        limit = max(self.limit - 0.5 * oneshot, self.limit * 0.5)
        pieces = self.semantic_splitter.split(u.text, limit, self.max_chars)

        chunks = []
        for n, piece in enumerate(pieces):
            tags = u.tags if n == 0 else [t for t in u.tags if t not in ExpressionTagger.ONE_SHOT]
            text = (" ".join(tags) + " " + piece).strip() if tags else piece
            if n < len(pieces) - 1:
                pause = PAUSE_MS["piece"]
            else:
                pause = PAUSE_MS["paragraph"] if u.para_end else PAUSE_MS["segment"]
            chunks.append(AudioChunk(text, u.speaker, u.kind, 0, list(tags), 0.0, pause, u.para, u.para))
        return chunks

    def _merge_narration(self, chunks: List[AudioChunk]) -> List[AudioChunk]:
        merged: List[AudioChunk] = []
        for c in chunks:
            p = merged[-1] if merged else None
            if (p and c.chunk_type == p.chunk_type == "narration" and c.speaker == p.speaker
                    and not c.expression_tags and not p.expression_tags):
                combined = p.text + " " + c.text
                if self.semantic_splitter.fits(combined, self.limit, self.max_chars):
                    p.text = combined
                    p.pause_after_ms = c.pause_after_ms
                    p.paragraph = c.paragraph
                    continue
            merged.append(c)
        return merged


# =============================================================================
# Delivery: emotion from context -> performance direction for the TTS model
# =============================================================================
#
# A line's emotion is rarely in the quote itself. In
#     "You should see this."  His voice sounded strange. Fearful.
# the words are neutral; the sentences after it say how it was said. So each
# line is scored from (weights in brackets):
#   * its speech tag / expression tags                 [1.0]
#   * sentences right after it about the speaker       [1.0, 0.8]  (name, his/her, "voice", or a
#     one-word fragment like "Fearful." that follows one of those)
#   * the action just before it                        [0.8]
#   * the quote's own words                            [0.4]
#   * the mood of the surrounding narration            [0.35]
# The winning emotion becomes a direction such as
#     "Speak quietly, with a fearful, slightly unsteady voice."
# Narration gets a direction only when the passage is clearly emotional.

EMOTION_WORDS = {
    "fear": r"fear\w*|afraid|scared|terrif\w*|frighten\w*|panic\w*|dread\w*|nervous\w*|anxious\w*|anxiety|"
            r"uneas\w*|trembl\w*|shak(?:y|ing|en)|tremor|horror|horrif\w*|alarm\w*|chill\w*|pale(?:d)?|vulnerable",
    "tense": r"tens(?:e|ed|ion)|tighten\w*|tightly|strain\w*|stiff\w*|clench\w*|worr\w*|urgent\w*|urgency|"
             r"desperate\w*|knuckles?(?:\s+\w+){0,2}\s+white|gripp\w*|clutch\w*|"
             r"held (?:his|her|their|my) breath|took a (?:deep |long |slow )?breath|jaw\w*|harsh",
    # serious, heavy, quiet dread - bad news sinking in
    "grave": r"grim\w*|grav(?:e|ely)|somber\w*|sombre|bleak\w*|ominous\w*|doom\w*|perish\w*|"
             r"collaps\w*|catastroph\w*|apocalyp\w*|extinct\w*|"
             r"closed (?:his|her|their|my) eyes|hung (?:between|in the air|over)|"
             r"(?:nobody|no one|neither) (?:spoke|moved|answered|said anything)|"
             r"(?:room|world|lab|street)s? (?:became|went|fell|grew) (?:quiet|silent|still)|"
             r"looked away|stared (?:at|into) (?:nothing|the floor|the ground|the distance)",
    "sad": r"sad\w*|sorrow\w*|grie\w*|tears?|cry|cried|crying|sob\w*|mourn\w*|despair\w*|heartbr\w*|"
           r"miserab\w*|choked|weep\w*|wept|die|dying|death|loss",
    "angry": r"anger|angr\w*|furious|fury|rage|raging|snapp?\w*|snarl\w*|glar\w*|scowl\w*|seeth\w*|hiss\w*|"
             r"bitter\w*|growl\w*",
    "surprise": r"surpris\w*|shock\w*|stun\w*|astonish\w*|startl\w*|gasp\w*|disbelie\w*|amaz\w*|unbeliev\w*",
    "confused": r"confus\w*|puzzl\w*|frown\w*|bewilder\w*|baffl\w*|uncertain\w*|squint\w*|doubt\w*",
    "joy": r"happ(?:y|ily|iness)|joy\w*|delight\w*|beam\w*|grin\w*|smil\w*|laugh\w*|cheer\w*|excit\w*|"
           r"eager\w*|thrill\w*|reliev\w*|relief",
    "calm": r"calm\w*|gentl\w*|soft(?:ly)?|peace\w*|serene\w*|relax\w*",
    "tired": r"tired|exhaust\w*|weary|wearily|yawn\w*|sleepy|drained|sleepless\w*|"
             r"(?:haven't|hadn't|hasn't|have not|had not|not|barely|n't) slept|no sleep|"
             r"rubbed (?:his|her|their|my) (?:eyes|temples|face)|bags under",
}
# weak hints count half: they colour a scene but don't name a feeling
WEAK_EMOTION_WORDS = {
    "tense": r"strange\w*|wrong|impossible|hesitat\w*|swallow\w*|concern\w*|classified|silent|stared|"
             r"(?:his|her|their) expression",
    "grave": r"worse|declin\w*|weaken\w*|erod\w*|vulnerable|single word|quiet(?:ly)?|silence|faster than|"
             r"looked (?:toward|at|up at) the (?:stars|sky)",
}
_EMO_RE = {e: re.compile(rf"(?<![\w'])(?:{w})(?![\w'])", re.I) for e, w in EMOTION_WORDS.items()}
_WEAK_RE = {e: re.compile(rf"(?<![\w'])(?:{w})(?![\w'])", re.I) for e, w in WEAK_EMOTION_WORDS.items()}
_NEG_RE = re.compile(r"\b(?:not|no|never|n't|without)\s+(?:\w+\s+)?$", re.I)

DIALOGUE_DIRECTION = {
    "fear": "quietly, with a fearful, slightly unsteady voice",
    "tense": "in a tense, serious, restrained voice",
    "sad": "softly, with a sad, heavy voice",
    "angry": "with sharp, controlled anger",
    "surprise": "with surprised disbelief",
    "confused": "with puzzled, uncertain hesitation",
    "joy": "warmly, with bright, happy energy",
    "calm": "calmly and gently",
    "tired": "wearily, with low energy",
    "grave": "in a low, grave, heavy voice",
}
NARRATION_DIRECTION = {
    "fear": "Read in a low, hushed, suspenseful tone.",
    "tense": "Read in a low, hushed, suspenseful tone.",
    "sad": "Read gently, in a somber, heavy tone.",
    "angry": "Read with tight, simmering intensity.",
    "surprise": "Read with a sense of quiet astonishment.",
    "joy": "Read with warm, lively energy.",
    "calm": "Read in a calm, relaxed tone.",
    "tired": "Read slowly, in a weary tone.",
    "grave": "Read in a low, grave, measured tone.",
}
# expression tags from the chunker -> delivery cues (vocal events like [sigh] stay in the text)
TAG_DIRECTIONS = {
    "whisper": "whispering", "murmur": "murmuring under their breath", "mumble": "mumbling",
    "shout": "shouting", "quiet": "speaking quietly", "loud": "speaking loudly",
    "fast": "speaking quickly", "slow": "speaking slowly", "sarcastic": "with a sarcastic edge",
    "excited": "sounding excited", "crying": "crying, voice breaking", "smirk": "with a wry, amused tone",
    "angry": "sounding angry", "sad": "sounding sad", "happy": "sounding happy",
    "fearful": "sounding afraid", "surprised": "sounding surprised", "disgusted": "sounding disgusted",
}
TAG_EMOTION = {"angry": "angry", "sad": "sad", "happy": "joy", "fearful": "fear", "surprised": "surprise",
               "crying": "sad", "excited": "joy", "shout": "angry", "whisper": "tense"}
DIALOGUE_MIN, NARRATION_MIN = 0.7, 1.4


def _emotion_hits(sentence: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for table, factor in ((_EMO_RE, 1.0), (_WEAK_RE, 0.5)):
        for e, rx in table.items():
            n = sum(1 for m in rx.finditer(sentence) if not _NEG_RE.search(sentence[:m.start()]))
            if n:
                out[e] = min(out.get(e, 0) + factor * n, 2)
    return out


def _sentences(text: str) -> List[str]:
    t = re.sub(r"^\s*(\[[^\]]+\]\s*)+", "", text or "")
    return [t[a:b].strip() for a, b in sentence_spans(t)] or ([t.strip()] if t.strip() else [])


def _about_speaker(sentence: str, speaker: str, gender: str) -> float:
    """How likely a narration sentence describes how `speaker` sounds/feels (0..1)."""
    s = sentence.strip()
    names = {speaker} | {p for p in speaker.split() if len(p) > 2}
    if any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", s) for n in names):
        return 1.0
    if re.search(r"\b(voice|tone|words|whisper\w*|said|asked)\b", s, re.I):
        return 0.9
    first = (re.match(r"\W*(\w+)", s) or [None, ""])[1].lower()
    male, female = {"he", "his", "him"}, {"she", "her", "hers"}
    if first in male | female | {"they", "their"}:
        if gender == "male":
            return 1.0 if first in male else 0.2
        if gender == "female":
            return 1.0 if first in female else 0.2
        return 0.6
    return 0.0


def _get(c, k, default=None):
    return c.get(k, default) if isinstance(c, dict) else getattr(c, k, default)


def _set(c, k, v):
    if isinstance(c, dict):
        c[k] = v
    else:
        setattr(c, k, v)


def assign_delivery(chunks, genders: Optional[Dict[str, str]] = None) -> None:
    """Fill `emotion` and `delivery` on every chunk (AudioChunks or dicts), in place.
    Chunks whose delivery was set by hand (`delivery_custom`) are left alone."""
    genders = genders or {}
    n = len(chunks)
    texts = [_get(c, "text") or "" for c in chunks]
    kinds = [_get(c, "chunk_type") for c in chunks]

    # scene mood: emotion words in nearby narration (3 chunks back, 1 ahead), per chunk
    nar_hits = [(_emotion_hits(texts[i]) if kinds[i] in ("narration", "internal_monologue") else {}) for i in range(n)]
    def mood(i: int) -> Dict[str, float]:
        m: Dict[str, float] = defaultdict(float)
        for j in range(max(0, i - 3), min(n, i + 2)):
            if kinds[j] in STRUCTURAL_TYPES and j < i:
                m.clear()                       # a chapter/scene break resets the mood
                continue
            for e, h in nar_hits[j].items():
                m[e] += h
        return m

    scores: List[Dict[str, float]] = [dict() for _ in range(n)]
    for i, c in enumerate(chunks):
        kind = kinds[i]
        if kind in STRUCTURAL_TYPES:
            continue
        sc: Dict[str, float] = defaultdict(float)
        for e, v in mood(i).items():
            sc[e] += 0.35 * min(v, 3)
        if kind in ("dialogue", "internal_monologue"):
            speaker = _get(c, "speaker") or ""
            gender = genders.get(speaker, "unknown")
            start = _get(c, "para_start", -1)
            start = _get(c, "paragraph", -1) if start is None or start < 0 else start
            end = _get(c, "paragraph", -1)
            for t in _get(c, "expression_tags") or []:
                e = TAG_EMOTION.get(t.strip("[]").lower())
                if e:
                    sc[e] += 1.0
            for e, h in _emotion_hits(texts[i]).items():
                sc[e] += 0.4 * h
            # action just before the line
            if i > 0 and kinds[i - 1] == "narration" and 0 <= start - (_get(chunks[i - 1], "paragraph", -1)) <= 1:
                for sent in _sentences(texts[i - 1])[-2:]:
                    w = 0.8 * max(_about_speaker(sent, speaker, gender), 0.3)
                    for e, h in _emotion_hits(sent).items():
                        sc[e] += w * h
            # what the narration says right after it
            if i + 1 < n and kinds[i + 1] == "narration":
                nxt = chunks[i + 1]
                ns = _get(nxt, "para_start", -1)
                ns = _get(nxt, "paragraph", -1) if ns is None or ns < 0 else ns
                if 0 <= ns - end <= 1:
                    prev_rel = 0.0
                    for k, sent in enumerate(_sentences(texts[i + 1])[:3]):
                        rel = _about_speaker(sent, speaker, gender)
                        if len(sent.split()) <= 2 and prev_rel >= 0.6:   # "Fearful." after "His voice..."
                            rel = max(rel, prev_rel)
                        w = (1.0 if k == 0 else 0.8) * rel
                        for e, h in _emotion_hits(sent).items():
                            sc[e] += w * h
                        prev_rel = rel if rel else prev_rel * 0.5
        else:
            for e, h in nar_hits[i].items():
                sc[e] += 0.6 * h
        scores[i] = dict(sc)

    # one speaker's lines in one paragraph share a feeling: "Temperature drop confirmed," ... "Same result."
    groups: Dict[tuple, List[int]] = defaultdict(list)
    for i in range(n):
        if kinds[i] == "dialogue":
            groups[(_get(chunks[i], "speaker"), _get(chunks[i], "paragraph"))].append(i)
    for idxs in groups.values():
        if len(idxs) > 1:
            merged: Dict[str, float] = defaultdict(float)
            for i in idxs:
                for e, v in scores[i].items():
                    merged[e] = max(merged[e], v)
            for i in idxs:
                scores[i] = dict(merged)

    for i, c in enumerate(chunks):
        if _get(c, "delivery_custom"):
            continue
        kind, sc = kinds[i], scores[i]
        best = max(sc.items(), key=lambda kv: kv[1]) if sc else (None, 0.0)
        cues = [TAG_DIRECTIONS[t.strip("[]").lower()] for t in (_get(c, "expression_tags") or [])
                if t.strip("[]").lower() in TAG_DIRECTIONS]
        emotion, delivery = None, None
        if kind in ("dialogue", "internal_monologue"):
            if best[1] >= DIALOGUE_MIN:
                emotion = best[0]
            parts = ([DIALOGUE_DIRECTION[emotion]] if emotion else []) + cues
            if kind == "internal_monologue":
                parts.append("as a quiet inner thought")
            if not parts and (sc.get("fear", 0) + sc.get("tense", 0) + sc.get("grave", 0)) >= 0.5:
                parts = ["in a subdued, serious tone"]      # a tense scene: no bright, chirpy lines
                emotion = "tense"
            if parts:
                delivery = "Speak " + ", ".join(dict.fromkeys(parts)) + "."
        elif kind == "narration" and best[1] >= NARRATION_MIN and best[0] in NARRATION_DIRECTION:
            emotion, delivery = best[0], NARRATION_DIRECTION[best[0]]
        _set(c, "emotion", emotion)
        _set(c, "delivery", delivery)


# =============================================================================
# Pauses between chunks
# =============================================================================

def _end_of(text: str) -> str:
    """The punctuation a chunk really ends on, ignoring closing quotes/brackets."""
    t = re.sub(r"[\s\"'\u201d\u2019)\]]+$", "", text)
    if t.endswith(("...", "\u2026")):
        return "ellipsis"
    if t.endswith(("--", "\u2014", "-")):
        return "dash"
    if t[-1:] in ".!?":
        return "stop"
    if t[-1:] in ",;:":
        return "comma"
    return "none"


def natural_pause(c, n) -> int:
    """
    Silence (ms) after chunk `c`, given the next chunk `n` (None at the end).
    Works on AudioChunk objects or dicts with the same fields.

    Inside a paragraph the pause follows punctuation, like a reader breathing:
        "Run the simulation one more time,"  ->250->  she said.
        ...his workstation.  ->400->  "That's the fourth run."
        "I was just--"  ->120->  (interrupted)
    Between paragraphs it follows the scene: a reply in a conversation is
    quicker than a new paragraph of narration.
    """
    get = (lambda o, k: o.get(k)) if isinstance(c, dict) else getattr
    ctype = get(c, "chunk_type")
    if ctype in ("chapter_heading", "title"):
        return 2000 if ctype == "chapter_heading" else 1500
    if ctype == "scene_break":
        return 1500
    if ctype == "time_jump":
        return 900
    if n is None:
        return 1500

    ntype = get(n, "chunk_type")
    end = _end_of(get(c, "text") or "")
    n_start = get(n, "para_start")
    same_para = get(c, "paragraph") == (n_start if n_start is not None and n_start >= 0 else get(n, "paragraph"))

    if same_para:
        pause = {"comma": 250, "dash": 120, "ellipsis": 550, "stop": 400, "none": 120}[end]
    else:
        talk = ("dialogue", "internal_monologue")
        if ctype in talk and ntype in talk:
            pause = 600 if get(c, "speaker") != get(n, "speaker") else 500
        elif ctype in talk or ntype in talk:
            pause = 650
        else:
            pause = 750
        if end == "ellipsis":
            pause += 250
        elif end == "dash":
            pause -= 200
    if ntype in ("chapter_heading", "title"):
        pause = max(pause, 1500)
    return pause


def assign_pauses(chunks) -> None:
    """Fill pause_after_ms for a list of AudioChunks or chunk dicts, in place."""
    for i, c in enumerate(chunks):
        n = chunks[i + 1] if i + 1 < len(chunks) else None
        p = natural_pause(c, n)
        if isinstance(c, dict):
            c["pause_after_ms"] = p
        else:
            c.pause_after_ms = p


# =============================================================================
# Output helpers
# =============================================================================

def chunks_to_json(chunks: List[AudioChunk], output_path: str) -> None:
    """Export chunks to a JSON file."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(chunks)} chunks to {output_path}")


def print_chunks(chunks: List[AudioChunk]) -> None:
    """Pretty print chunks for debugging."""
    print("\n" + "=" * 60)
    print("AUDIOBOOK CHUNKS (ML)")
    print("=" * 60)
    for c in chunks:
        tags = " ".join(c.expression_tags)
        print(f"\n[{c.index}] Speaker: {c.speaker} | Type: {c.chunk_type}")
        if tags:
            print(f"    Tags: {tags}")
        print(f"    Length: {len(c.text)} chars | ~{c.est_duration:.1f}s | pause {c.pause_after_ms} ms")
        print(f"    Text: {c.text[:100] + '...' if len(c.text) > 100 else c.text}")
        print("-" * 40)


def print_summary(chunks: List[AudioChunk], max_seconds: float = 20.0) -> None:
    """Duration statistics + attribution quality overview."""
    if not chunks:
        print("No chunks.")
        return
    durs = [c.est_duration for c in chunks]
    spoken = [c for c in chunks if c.chunk_type not in STRUCTURAL_TYPES]
    over = [c for c in chunks if c.est_duration > max_seconds]
    per_speaker: Dict[str, float] = defaultdict(float)
    for c in chunks:
        per_speaker[c.speaker] += c.est_duration
    dialogue = [c for c in chunks if c.chunk_type == "dialogue"]
    unknown = [c for c in dialogue if c.speaker == "unknown"]

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Chunks: {len(chunks)} ({len(spoken)} spoken)")
    print(f"Estimated audio: {sum(durs) / 60:.1f} min | avg {statistics.mean(durs):.1f}s | "
          f"median {statistics.median(durs):.1f}s | max {max(durs):.1f}s")
    print(f"Chunks over {max_seconds:.0f}s: {len(over)}")
    if dialogue:
        print(f"Dialogue chunks with unknown speaker: {len(unknown)}/{len(dialogue)}")
    print("Estimated time per speaker: " +
          ", ".join(f"{s} {t:.0f}s" for s, t in sorted(per_speaker.items(), key=lambda x: -x[1])))


# =============================================================================
# CLI
# =============================================================================

DEFAULT_KNOWN_CHARACTERS = {"Rho": {"gender": "neutral", "aliases": ["AI", "the AI"]}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Chunk a story into duration-limited TTS chunks.")
    ap.add_argument("input", nargs="?", default="test_story.txt", help="text file (default: test_story.txt)")
    ap.add_argument("-o", "--output", default="chunks_output_ml.json")
    ap.add_argument("--max-seconds", type=float, default=20.0, help="TTS model limit per chunk")
    ap.add_argument("--margin", type=float, default=0.90, help="aim for max-seconds * margin")
    ap.add_argument("--max-chars", type=int, default=None, help="optional extra character cap")
    ap.add_argument("--sps", type=float, default=3.8, help="estimator speech rate (syllables/second)")
    ap.add_argument("--characters", help="JSON file: {name: {gender, aliases}} (default: Rho the AI)")
    ap.add_argument("--spacy-model", default="en_core_web_sm")
    ap.add_argument("--emotion", action="store_true", help="enable the ML emotion model (slower)")
    ap.add_argument("--no-tags", action="store_true", help="disable rule-based expression tags")
    ap.add_argument("--no-semantic", action="store_true", help="disable sentence-transformers")
    ap.add_argument("--no-merge", action="store_true", help="don't merge short narration chunks")
    ap.add_argument("--quiet", action="store_true", help="don't print every chunk")
    args = ap.parse_args(argv)

    if not os.path.exists(args.input):
        print(f"Input file '{args.input}' not found.")
        print("\nUsage example:")
        print("  chunker = MLChunker(use_emotion=False, max_seconds=20)")
        print('  chunks = chunker.chunk_text("Your story text here...")')
        print("  print_chunks(chunks)")
        return 1

    known = DEFAULT_KNOWN_CHARACTERS
    if args.characters:
        with open(args.characters, "r", encoding="utf-8") as f:
            known = json.load(f)

    with open(args.input, "r", encoding="utf-8") as f:
        story_text = f.read()

    print("=" * 60)
    print("ML-BASED AUDIOBOOK CHUNKER (duration-aware)")
    print("=" * 60)

    chunker = MLChunker(
        use_emotion=args.emotion, max_seconds=args.max_seconds, use_semantic=not args.no_semantic,
        safety_margin=args.margin, max_chars=args.max_chars, syllables_per_second=args.sps,
        use_expression_tags=not args.no_tags, merge_narration=not args.no_merge,
        known_characters=known, spacy_model=args.spacy_model,
    )
    chunks = chunker.chunk_text(story_text)

    if not args.quiet:
        print_chunks(chunks)
    print_summary(chunks, args.max_seconds)
    chunks_to_json(chunks, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
