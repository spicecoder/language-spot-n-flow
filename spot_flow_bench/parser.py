"""
spot_flow_bench/parser.py
-------------------------
Repeatable, dataset-agnostic Spot [Grab], Flow, and [STOP-RESET] parser
with GPT-2 BPE alignment (`tiktoken`).

Supports two pluggable parsing engines:
  1. `heuristic`: Fast, deterministic cognitive parser that segments any raw
     text corpus (dramatic plays, prose, technical text) in seconds while
     enforcing working-memory pulse boundaries (2-4 Grabs per pulse).
  2. `ollama`: Semantic LLM parser querying a local/LAN Ollama server
     (e.g., HP Omen at http://192.168.20.50:11434 with gemma4:latest or
     qwen3.6:latest) to generate gold-standard Spot/Flow annotations on
     curated slices or new domain datasets.

Outputs a unified dataset directory under `spot_flow_bench/data/<name>/`:
  - `<name>_pulses.jsonl`: Human-readable pulse records
  - `train.pt` / `val.pt`: GPT-2 BPE token streams with aligned `pulse_ids`,
    `stop_mask`, `role_labels` (1=GRAB, 0=FLOW), and `role_valid`
  - `meta.json`: Corpus statistics (Grabs/pulse distribution, pulse lengths,
    vocab size, STOP token ID, split sizes)
"""

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import tiktoken
import torch

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

BUILTIN_CORPUS_URLS = {
    "shakespeare": [TINY_SHAKESPEARE_URL],
    "russell": [
        "https://www.gutenberg.org/cache/epub/25447/pg25447.txt",  # Mysticism and Logic (1917)
    ],
    "russell_collection": [
        "https://www.gutenberg.org/cache/epub/25447/pg25447.txt",  # Mysticism and Logic
        "https://www.gutenberg.org/cache/epub/5827/pg5827.txt",    # The Problems of Philosophy
        "https://www.gutenberg.org/cache/epub/2529/pg2529.txt",    # The Analysis of Mind
    ],
}

GPT2_BASE_VOCAB_SIZE = 50257
STOP_TOKEN_ID = 50257
PULSE_VOCAB_SIZE = 50258  # 50257 GPT-2 BPE tokens + 1 dedicated [STOP] token

# Expanded cognitive Flow lexicon: kinetic verbs, state-shift verbs, copulas /
# equivalence locks, directional prepositions, and causal/contrastive pivots.
FLOW_WORDS = {
    # Copulas / equivalence & modals
    "is", "are", "was", "were", "be", "been", "being", "am", "art", "wast", "wert",
    "have", "has", "had", "hath", "hast", "do", "does", "did", "doth", "dost",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "wilt", "wouldst", "shalt", "shouldst", "canst", "mayst", "let", "lets",
    # High-frequency kinetic, perceptual, causal, and dramatic action verbs
    "go", "goes", "went", "gone", "going", "come", "comes", "came", "coming",
    "make", "makes", "made", "take", "takes", "took", "taken", "give", "gives", "gave", "given",
    "see", "sees", "saw", "seen", "look", "looks", "looked", "hear", "hears", "heard",
    "speak", "speaks", "spoke", "spoken", "say", "says", "said", "tell", "tells", "told",
    "know", "knows", "knew", "known", "know't", "think", "thinks", "thought",
    "find", "finds", "found", "keep", "keeps", "kept", "hold", "holds", "held",
    "bring", "brings", "brought", "send", "sends", "sent", "leave", "leaves", "left",
    "put", "puts", "set", "sets", "run", "runs", "ran", "stand", "stands", "stood",
    "fall", "falls", "fell", "fallen", "rise", "rises", "rose", "risen",
    "turn", "turns", "turned", "move", "moves", "moved", "drive", "drives", "drove",
    "draw", "draws", "drew", "drawn", "break", "breaks", "broke", "broken",
    "strike", "strikes", "struck", "kill", "kills", "killed", "die", "dies", "died",
    "live", "lives", "lived", "love", "loves", "loved", "hate", "hates", "hated",
    "fear", "fears", "feared", "seek", "seeks", "sought", "call", "calls", "called",
    "ask", "asks", "asked", "answer", "answers", "answered", "show", "shows", "showed",
    "play", "plays", "played", "feel", "feels", "felt", "become", "becomes", "became",
    "seem", "seems", "seemed", "appear", "appears", "appeared", "remain", "remains",
    "grow", "grows", "grew", "grown", "lose", "loses", "lost", "win", "wins", "won",
    "meet", "meets", "met", "follow", "follows", "followed", "lead", "leads", "led",
    "carry", "carries", "carried", "cast", "throw", "throws", "threw", "fly", "flies", "flew",
    "weep", "weeps", "wept", "cry", "cries", "cried", "laugh", "laughs", "laughed",
    "pray", "prays", "prayed", "swear", "swears", "swore", "beg", "begs", "begged",
    "yield", "yields", "yielded", "relieve", "relieves", "relieved", "proceed", "proceeds",
    "revenge", "afflicts", "surfeits", "resolved", "famish", "accounted", "guess",
    "wish", "wishes", "wished", "hope", "hopes", "hoped", "desire", "desires",
    "command", "commands", "obey", "obeys", "serve", "serves", "served",
    "fight", "fights", "fought", "slay", "slays", "slew", "slain", "bleed", "bleeds",
    "burn", "burns", "burned", "burnt", "melt", "melts", "melted", "freeze", "froze",
    "open", "opens", "opened", "shut", "shuts", "close", "closes", "closed",
    "enter", "enters", "entered", "depart", "departs", "departed", "return", "returns",
    "stay", "stays", "stayed", "wait", "waits", "waited", "watch", "watches",
    "sit", "sits", "sat", "lie", "lies", "lay", "lain", "sleep", "sleeps", "slept",
    "wake", "wakes", "woke", "eat", "eats", "ate", "drink", "drinks", "drank",
    "wear", "wears", "wore", "bear", "bears", "bore", "borne", "buy", "buys", "bought",
    "pay", "pays", "paid", "sell", "sells", "sold", "read", "reads", "write", "writes", "wrote",
    "use", "uses", "used", "work", "works", "worked", "try", "tries", "tried",
    "help", "helps", "helped", "save", "saves", "saved", "change", "changes", "changed",
    "build", "builds", "built", "create", "creates", "cause", "causes", "caused",
    "force", "forces", "forced", "pull", "pulls", "pulled", "push", "pushes", "pushed",
    "catch", "catches", "caught", "reach", "reaches", "reached", "pass", "passes", "passed",
    "cross", "crosses", "crossed", "fill", "fills", "filled", "cover", "covers", "covered",
    "hang", "hangs", "hung", "snap", "snaps", "snapped", "blow", "blows", "blew",
    "lunge", "lunged", "dive", "dived", "roll", "rolled", "gallop", "galloped", "jump", "jumped",
    "bend", "bent", "scare", "scared", "multiply", "multiplied", "divide", "divided",
    "done", "away", "forth", "hither", "thither", "hence", "thence",
    # Spatial / directional vectors & prepositions
    "to", "into", "onto", "from", "out", "through", "across", "over", "under",
    "toward", "towards", "against", "upon", "with", "without", "within", "between",
    "among", "behind", "beyond", "around", "about", "by", "at", "in", "on", "of",
    "off", "up", "down", "near", "beside", "beneath", "above", "below",
    # Temporal / causal / contrastive pivots
    "but", "yet", "however", "though", "although", "if", "unless", "for",
    "because", "since", "therefore", "thus", "so", "then", "than", "as",
    "before", "after", "until", "till", "ere", "while", "whilst", "when", "where",
    "nor", "or",
}

PIVOT_BREAK_WORDS = {"but", "yet", "however", "therefore", "for", "though", "although", "while", "whilst"}

ATTACH_TO_GRAB = {
    "the", "a", "an", "this", "that", "these", "those",
    "my", "thy", "our", "your", "his", "her", "their", "its", "whose",
    "some", "any", "no", "every", "each", "all", "both", "such",
}

# Morphological verb/flow endings common in Shakespeare and English prose
FLOW_SUFFIX_RE = re.compile(r"^[a-z]{3,}(eth|est|ing|ed)$")
NON_FLOW_ENDINGS = {
    "king", "ring", "wing", "thing", "nothing", "something", "everything",
    "morning", "evening", "spring", "string", "bed", "red", "head", "bread",
    "dead", "steed", "need", "deed", "seed", "speed", "feed", "weed", "bleed",
    "breath", "death", "health", "wealth", "strength", "length", "earth",
    "best", "rest", "west", "chest", "guest", "test", "nest", "forest", "honest",
    "modest", "interest", "tempest", "harvest", "earnest", "breast", "feast",
    "beast", "least", "east", "priest", "jest", "quest", "crest",
}

OLLAMA_SYSTEM_PROMPT = """You are a cognitive linguistics engine analyzing text purely through Spot [Grab], Flow, and Cognitive Stop [Reset].
Ignore traditional grammar. Return ONLY valid JSON matching this schema:
{
  "segments": [
    {"type": "GRAB" | "FLOW", "text": "exact words from input", "stopResetAfter": false}
  ]
}
Rules:
1. Concatenate all "text" fields in order to reproduce the input sentence without dropping words.
2. "GRAB" = static anchor, entity, Scene container, or compressed concept (typically 2-4 Grabs per pulse).
3. "FLOW" = directional action, movement, causal push, state shift, pivot hinge, or equivalence lock.
4. Set "stopResetAfter": true whenever a cognitive pulse completes (always true on the last segment).
"""


def clean_gutenberg_text(raw_text: str) -> str:
    """
    Strips Project Gutenberg boilerplate headers/footers, publisher/index backmatter,
    footnote markers ([12]), and italic underscores (_word_) so prose models train
    on clean essay text.
    """
    text = raw_text.replace("\r\n", "\n")
    start_m = re.search(r"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.IGNORECASE)
    if start_m:
        text = text[start_m.end():]
    end_m = re.search(r"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK.*", text, flags=re.IGNORECASE | re.DOTALL)
    if end_m:
        text = text[:end_m.start()]

    # Drop trailing INDEX section if present
    idx_m = re.search(r"\n{3,}\s*INDEX\s*\n{2,}", text)
    if idx_m and idx_m.start() > len(text) * 0.65:
        text = text[:idx_m.start()]

    # Drop Transcriber's Note box if present
    text = re.sub(r"\+[-]+\+[\s\S]*?\+[-]+\+", "\n", text)
    # Remove inline footnote reference numbers like [12]
    text = re.sub(r"\[\d+\]", "", text)
    # Remove Gutenberg FOOTNOTES blocks cleanly
    text = re.sub(r"\nFOOTNOTES:\n[\s\S]*?(?=\n{3,}[IVXLC]+\n|\Z)", "\n\n", text)
    # Strip Gutenberg italic underscores (including multi-line _italic phrases_)
    text = re.sub(r"(?<!\w)_|_(?!\w)", "", text)
    return text.strip()


def _download_url_text(url: str) -> str:
    """
    Downloads UTF-8 text via urllib, falling back to system `curl` (which uses
    the native Windows Schannel / macOS Keychain CA store when Python's SSL
    bundle hits a local antivirus or corporate root certificate).
    """
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        res = subprocess.run(
            ["curl", "-fsSL", url],
            check=True,
            capture_output=True,
            timeout=60,
        )
        return res.stdout.decode("utf-8", errors="replace")


def fetch_builtin_corpus(dataset_name: str, out_dir: str) -> Tuple[str, str]:
    urls = BUILTIN_CORPUS_URLS[dataset_name]
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, f"raw_{dataset_name}.txt")
    bundled_path = os.path.join(os.path.dirname(__file__), "corpora", f"{dataset_name}.txt")

    if os.path.exists(bundled_path) and os.path.getsize(bundled_path) > 50_000:
        with open(bundled_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        source_desc = bundled_path
    elif os.path.exists(cache_path) and os.path.getsize(cache_path) > 50_000:
        with open(cache_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        source_desc = ", ".join(urls)
    else:
        parts = [_download_url_text(url) for url in urls]
        raw = "\n\n\n".join(parts)
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(raw)
        print(f"[Download] Saved '{dataset_name}' ({len(raw):,} chars) to {cache_path}")
        source_desc = ", ".join(urls)

    if "PROJECT GUTENBERG" in raw.upper():
        # Clean each Gutenberg book separately if concatenated
        if "The Project Gutenberg eBook" in raw:
            chunks = re.split(r"(?=The Project Gutenberg eBook)", raw)
            cleaned_chunks = [clean_gutenberg_text(c) for c in chunks if c.strip()]
            text = "\n\n\n".join(cleaned_chunks)
        else:
            text = clean_gutenberg_text(raw)
    else:
        text = raw
    return text, source_desc


def split_corpus_into_units(raw_text: str, max_units: Optional[int] = None) -> List[Tuple[str, str]]:
    """
    Dataset-agnostic splitter:
    - Auto-detects dramatic plays (blocks with short "SPEAKER:" headers).
    - Handles philosophical/technical prose cleanly without false speaker splits.
    Returns list of (speaker_or_section, sentence_text) pairs in original order.
    """
    units: List[Tuple[str, str]] = []
    current_speaker = "Narrator"

    blocks = [b for b in re.split(r"\n\s*\n", raw_text.strip()) if b.strip()]
    # Auto-detect whether this corpus is a play with speaker headers
    speaker_like = 0
    for block in blocks[:200]:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) > 1 and lines[0].endswith(":") and len(lines[0]) <= 30 and len(lines[0].split()) <= 3:
            speaker_like += 1
    is_play = (speaker_like / max(len(blocks[:200]), 1)) >= 0.15

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        if is_play and lines[0].endswith(":") and len(lines[0]) <= 36 and len(lines) > 1:
            current_speaker = lines[0][:-1].strip()
            body = " ".join(lines[1:])
        else:
            body = " ".join(lines)

        # Skip short all-caps chapter headings / Roman numerals / TOC noise in prose
        if not is_play and len(body.split()) <= 3 and re.match(r"^[IVXLC\d\.\s\*]+$", body):
            continue

        # Split into sentence-like units preserving punctuation
        sentences = re.split(r"(?<=[.!?;])\s+", body)
        for sent in sentences:
            cleaned = re.sub(r"\s+", " ", sent).strip()
            if not cleaned:
                continue
            units.append((current_speaker, cleaned))
            if max_units is not None and len(units) >= max_units:
                return units
    return units


def _is_flow_word(norm: str) -> bool:
    if not norm:
        return False
    if norm in FLOW_WORDS:
        return True
    if norm in NON_FLOW_ENDINGS:
        return False
    if FLOW_SUFFIX_RE.match(norm):
        return True
    return False


def segment_heuristic(speaker: str, sentence: str, grab_ceiling: int = 4) -> Dict:
    """
    Fast deterministic Spot [Grab], Flow & [STOP-RESET] segmenter.
    Enforces clause/colon breaks and soft working-memory resets on pivots
    when active Grabs reach `grab_ceiling`.
    """
    raw_tokens = sentence.split()
    segments: List[Dict[str, str]] = []

    current_type: Optional[str] = None
    current_words: List[str] = []
    grabs_in_pulse = 0

    def flush_current():
        nonlocal current_type, current_words, grabs_in_pulse
        if current_type and current_words:
            segments.append({"type": current_type, "text": " ".join(current_words)})
            if current_type == "GRAB":
                grabs_in_pulse += 1
        current_type = None
        current_words = []

    for i, tok in enumerate(raw_tokens):
        norm = re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", tok).lower()

        # Soft cognitive reset before a pivot hinge when working memory already holds >= 2 Grabs
        if norm in PIVOT_BREAK_WORDS and (grabs_in_pulse >= 2 or (grabs_in_pulse == 1 and current_type == "GRAB")):
            flush_current()
            if segments and segments[-1]["type"] != "STOP":
                segments.append({"type": "STOP", "text": "[STOP-RESET]"})
                grabs_in_pulse = 0

        if norm in ATTACH_TO_GRAB:
            assigned_type = "GRAB"
        elif _is_flow_word(norm):
            assigned_type = "FLOW"
        else:
            assigned_type = "GRAB"

        if assigned_type != current_type:
            flush_current()
            # If a single unpunctuated clause exceeds grab_ceiling Grabs, insert an innate STOP reset
            if assigned_type == "GRAB" and grabs_in_pulse >= grab_ceiling:
                if segments and segments[-1]["type"] != "STOP":
                    segments.append({"type": "STOP", "text": "[STOP-RESET]"})
                    grabs_in_pulse = 0
            current_type = assigned_type
            current_words = [tok]
        else:
            current_words.append(tok)

        # Hard internal boundary on colons/semicolons
        if tok.endswith((":", ";")) and i < len(raw_tokens) - 1:
            flush_current()
            if segments and segments[-1]["type"] != "STOP":
                segments.append({"type": "STOP", "text": "[STOP-RESET]"})
                grabs_in_pulse = 0

    flush_current()
    if not segments or segments[-1]["type"] != "STOP":
        segments.append({"type": "STOP", "text": "[STOP-RESET]"})

    return _finalize_record(speaker, sentence, segments)


def segment_ollama(
    speaker: str,
    sentence: str,
    ollama_url: str,
    model: str,
    think: bool = False,
) -> Dict:
    """
    Semantic Spot/Flow parser backed by a local or LAN Ollama server.
    Falls back to `segment_heuristic` if the LLM returns malformed output.
    """
    url = f"{ollama_url.rstrip('/')}/api/chat"
    payload = json.dumps({
        "model": model,
        "stream": False,
        "format": "json",
        "think": think,
        "options": {"temperature": 0.1},
        "messages": [
            {"role": "system", "content": OLLAMA_SYSTEM_PROMPT},
            {"role": "user", "content": f'Analyze this sentence: "{sentence}"'},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body.get("message", {}).get("content", "")
        content = re.sub(r"<think>[\s\S]*?</think>", "", content, flags=re.IGNORECASE).strip()
        parsed = json.loads(content)
        raw_segs = parsed.get("segments", [])
        if not isinstance(raw_segs, list) or not raw_segs:
            raise ValueError("Empty segments list from Ollama")

        segments: List[Dict[str, str]] = []
        for s in raw_segs:
            stype = str(s.get("type", "GRAB")).upper()
            if stype not in ("GRAB", "FLOW"):
                stype = "GRAB"
            stext = str(s.get("text", "")).strip()
            if stext:
                segments.append({"type": stype, "text": stext})
            if s.get("stopResetAfter"):
                segments.append({"type": "STOP", "text": "[STOP-RESET]"})

        if not segments or segments[-1]["type"] != "STOP":
            segments.append({"type": "STOP", "text": "[STOP-RESET]"})
        rec = _finalize_record(speaker, sentence, segments)
        rec["parser"] = f"ollama/{model}"
        return rec
    except Exception:
        rec = segment_heuristic(speaker, sentence)
        rec["parser"] = "heuristic_fallback"
        return rec


def _finalize_record(speaker: str, sentence: str, segments: List[Dict[str, str]]) -> Dict:
    sig_parts: List[str] = []
    max_grabs = 0
    cur_grabs = 0
    pulse_grabs: List[int] = []

    for seg in segments:
        if seg["type"] == "STOP":
            sig_parts.append("[STOP-RESET]")
            if cur_grabs > 0:
                pulse_grabs.append(cur_grabs)
            max_grabs = max(max_grabs, cur_grabs)
            cur_grabs = 0
        else:
            sig_parts.append(f"[{seg['type']}: {seg['text']}]")
            if seg["type"] == "GRAB":
                cur_grabs += 1

    return {
        "speaker": speaker,
        "sentence": sentence,
        "segments": segments,
        "pulseSignature": " -> ".join(sig_parts),
        "maxGrabsPerPulse": max_grabs,
        "pulseGrabCounts": pulse_grabs,
        "parser": "heuristic",
    }


def encode_records_to_gpt2_bpe(
    records: List[Dict],
    include_speaker: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Converts parsed Spot/Flow records into a contiguous GPT-2 BPE token stream
    with per-token `pulse_ids`, `stop_mask`, `role_labels` (1.0=GRAB, 0.0=FLOW),
    and `role_valid`.
    """
    enc = tiktoken.get_encoding("gpt2")

    tokens: List[int] = []
    pulse_ids: List[int] = []
    stop_mask: List[bool] = []
    role_labels: List[float] = []
    role_valid: List[bool] = []

    pulse_counter = 0
    prev_speaker: Optional[str] = None

    for rec in records:
        speaker = rec.get("speaker", "Narrator")
        if include_speaker and speaker != "Narrator" and speaker != prev_speaker:
            prefix = f"\n{speaker}:\n" if tokens else f"{speaker}:\n"
            spk_ids = enc.encode(prefix)
            tokens.extend(spk_ids)
            pulse_ids.extend([pulse_counter] * len(spk_ids))
            stop_mask.extend([False] * len(spk_ids))
            role_labels.extend([1.0] * len(spk_ids))  # Speaker acts as a Scene/Entity GRAB anchor
            role_valid.extend([True] * len(spk_ids))
            prev_speaker = speaker

        first_in_sentence = True
        for seg in rec["segments"]:
            if seg["type"] == "STOP":
                tokens.append(STOP_TOKEN_ID)
                pulse_ids.append(pulse_counter)
                stop_mask.append(True)
                role_labels.append(-1.0)
                role_valid.append(False)
                pulse_counter += 1
            else:
                text_chunk = seg["text"] if first_in_sentence else " " + seg["text"]
                first_in_sentence = False
                bpe_ids = enc.encode(text_chunk)
                role_val = 1.0 if seg["type"] == "GRAB" else 0.0
                tokens.extend(bpe_ids)
                pulse_ids.extend([pulse_counter] * len(bpe_ids))
                stop_mask.extend([False] * len(bpe_ids))
                role_labels.extend([role_val] * len(bpe_ids))
                role_valid.extend([True] * len(bpe_ids))

        # Preserve natural newline separation inside the next pulse boundary
        nl_ids = enc.encode("\n")
        tokens.extend(nl_ids)
        pulse_ids.extend([pulse_counter] * len(nl_ids))
        stop_mask.extend([False] * len(nl_ids))
        role_labels.extend([-1.0] * len(nl_ids))
        role_valid.extend([False] * len(nl_ids))

    return {
        "tokens": torch.tensor(tokens, dtype=torch.long),
        "pulse_ids": torch.tensor(pulse_ids, dtype=torch.long),
        "stop_mask": torch.tensor(stop_mask, dtype=torch.bool),
        "role_labels": torch.tensor(role_labels, dtype=torch.float32),
        "role_valid": torch.tensor(role_valid, dtype=torch.bool),
    }


def prepare_dataset(
    dataset_name: str = "shakespeare",
    input_txt: Optional[str] = None,
    out_root: str = "spot_flow_bench/data",
    parser_mode: str = "heuristic",
    ollama_url: str = "http://192.168.20.50:11434",
    ollama_model: str = "gemma4:latest",
    max_units: Optional[int] = None,
    val_fraction: float = 0.10,
    grab_ceiling: int = 4,
) -> Dict:
    out_dir = os.path.join(out_root, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    if input_txt is not None:
        with open(input_txt, "r", encoding="utf-8") as f:
            raw_text = f.read()
        if "PROJECT GUTENBERG" in raw_text.upper():
            raw_text = clean_gutenberg_text(raw_text)
        source_desc = input_txt
    elif dataset_name in BUILTIN_CORPUS_URLS:
        raw_text, source_desc = fetch_builtin_corpus(dataset_name, out_dir)
    else:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Built-ins: {list(BUILTIN_CORPUS_URLS.keys())}, "
            "or pass --input-txt <path> for any custom dataset."
        )

    units = split_corpus_into_units(raw_text, max_units=max_units)
    print(f"[Parser] Extracted {len(units):,} cognitive units from '{dataset_name}' ({len(raw_text):,} chars)")

    records: List[Dict] = []
    for idx, (spk, sent) in enumerate(units, start=1):
        if parser_mode == "ollama":
            rec = segment_ollama(spk, sent, ollama_url=ollama_url, model=ollama_model)
            if idx % 25 == 0 or idx == len(units):
                print(f"  [Ollama {ollama_model}] Parsed {idx}/{len(units)} units...")
        else:
            rec = segment_heuristic(spk, sent, grab_ceiling=grab_ceiling)
        rec["id"] = f"{dataset_name.upper()[:4]}-{idx:05d}"
        records.append(rec)

    jsonl_path = os.path.join(out_dir, f"{dataset_name}_pulses.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Contiguous train / val split at utterance boundaries (no data leakage across splits)
    split_idx = max(1, int(len(records) * (1.0 - val_fraction)))
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    train_tensors = encode_records_to_gpt2_bpe(train_records)
    val_tensors = encode_records_to_gpt2_bpe(val_records)

    torch.save(train_tensors, os.path.join(out_dir, "train.pt"))
    torch.save(val_tensors, os.path.join(out_dir, "val.pt"))

    all_pulse_grabs = [g for r in records for g in r.get("pulseGrabCounts", [])]
    mean_grabs = sum(all_pulse_grabs) / max(len(all_pulse_grabs), 1)
    within_2_4 = sum(1 for g in all_pulse_grabs if 1 <= g <= 4) / max(len(all_pulse_grabs), 1)

    total_tokens = int(train_tensors["tokens"].numel() + val_tensors["tokens"].numel())
    total_stops = int(train_tensors["stop_mask"].sum().item() + val_tensors["stop_mask"].sum().item())
    mean_tokens_per_pulse = total_tokens / max(total_stops, 1)

    grab_tokens = int(
        (train_tensors["role_labels"][train_tensors["role_valid"]] == 1.0).sum().item()
        + (val_tensors["role_labels"][val_tensors["role_valid"]] == 1.0).sum().item()
    )
    valid_role_tokens = int(
        train_tensors["role_valid"].sum().item() + val_tensors["role_valid"].sum().item()
    )

    meta = {
        "dataset": dataset_name,
        "source": source_desc,
        "parser_mode": parser_mode,
        "ollama_model": ollama_model if parser_mode == "ollama" else None,
        "vocab_size": PULSE_VOCAB_SIZE,
        "stop_token_id": STOP_TOKEN_ID,
        "num_units": len(records),
        "train_units": len(train_records),
        "val_units": len(val_records),
        "train_tokens": int(train_tensors["tokens"].numel()),
        "val_tokens": int(val_tensors["tokens"].numel()),
        "total_tokens": total_tokens,
        "total_pulses": total_stops,
        "mean_tokens_per_pulse": round(mean_tokens_per_pulse, 2),
        "mean_grabs_per_pulse": round(mean_grabs, 2),
        "pct_pulses_le_4_grabs": round(100.0 * within_2_4, 1),
        "grab_token_fraction": round(grab_tokens / max(valid_role_tokens, 1), 3),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[Prepared] {dataset_name} in {meta['elapsed_sec']}s:")
    print(f"  Train BPE tokens: {meta['train_tokens']:,} | Val BPE tokens: {meta['val_tokens']:,}")
    print(f"  Total Pulses: {meta['total_pulses']:,} | Mean Tokens/Pulse: {meta['mean_tokens_per_pulse']}")
    print(f"  Mean Grabs/Pulse: {meta['mean_grabs_per_pulse']} ({meta['pct_pulses_le_4_grabs']}% <= 4 Grabs)")
    print(f"  GRAB token share: {100.0 * meta['grab_token_fraction']:.1f}% | FLOW token share: {100.0 * (1 - meta['grab_token_fraction']):.1f}%")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Prepare Spot/Flow GPT-2 BPE dataset")
    ap.add_argument("--dataset", default="shakespeare", help="Dataset name (default: shakespeare)")
    ap.add_argument("--input-txt", default=None, help="Path to any custom .txt corpus")
    ap.add_argument("--out-root", default="spot_flow_bench/data")
    ap.add_argument("--parser", choices=["heuristic", "ollama"], default="heuristic")
    ap.add_argument("--ollama-url", default="http://192.168.20.50:11434")
    ap.add_argument("--ollama-model", default="gemma4:latest")
    ap.add_argument("--max-units", type=int, default=None)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--grab-ceiling", type=int, default=4)
    args = ap.parse_args()

    prepare_dataset(
        dataset_name=args.dataset,
        input_txt=args.input_txt,
        out_root=args.out_root,
        parser_mode=args.parser,
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
        max_units=args.max_units,
        val_fraction=args.val_fraction,
        grab_ceiling=args.grab_ceiling,
    )
