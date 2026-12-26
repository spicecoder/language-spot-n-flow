"""
prepare_shakespeare_spot_flow.py
--------------------------------
Downloads (or uses offline fallback) Andrej Karpathy's Tiny Shakespeare dataset
from `karpathy/nanoGPT` (`data/shakespeare/prepare.py` source URL), segments the
dialogue into cognitive hunting sequences (`Spot [Grab]`, `Flow`, and
`[STOP-RESET]` boundaries), and outputs:
  1. `shakespeare_spot_flow_train.csv` (formatted identically to your ReactJS
     Blind Lab export so it feeds straight into `train_spot_flow_lora.py`).
  2. `shakespeare_spot_flow_train.jsonl` (structured pulse records for direct
     PyTorch / nanoGPT custom attention-mask training).

Note on nanoGPT's `data/shakespeare` vs `data/shakespeare_char`:
- `data/shakespeare` uses GPT-2 BPE subword tokens (which split words across
  arbitrary byte boundaries, obscuring cognitive anchors).
- This script replaces subword tokenization with Cognitive Pulse Segmentation:
  extracting complete `Spot [Grab]` anchors, `Flow` vectors, and `Stop [Reset]`
  boundaries directly from Shakespeare's dramatic lines.
"""

import csv
import json
import os
import re
import urllib.request
from typing import Dict, List, Tuple

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

OFFLINE_SHAKESPEARE_SAMPLE = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price.
Is't a verdict?

All:
No more talking on't; let it be done: away, away!

Second Citizen:
One word, good citizens.

First Citizen:
We are accounted poor citizens, the patricians good.
What authority surfeits on would relieve us: if they
would yield us but the superfluity, while it were
wholesome, we might guess they relieved us humanely;
but they think we are too dear: the leanness that
afflicts us, the object of our misery, is as an
inventory to particularise their abundance; our
sufferance is a gain to them. Let us revenge this with
our pikes, ere we become rakes: for the gods know I
speak this in hunger for bread, not in thirst for revenge.
"""

FLOW_MARKERS = {
    "proceed", "hear", "speak", "resolved", "die", "famish", "know", "know't",
    "is", "are", "was", "were", "be", "been", "let", "kill", "have", "done",
    "away", "accounted", "surfeits", "relieve", "yield", "guess", "relieved",
    "think", "afflicts", "particularise", "revenge", "become", "bring", "goes",
    "go", "come", "comes", "strike", "strikes", "falls", "fall", "turns", "turned",
    "drives", "draw", "draws", "yields", "breaks", "move", "moves", "fly", "flies",
    "give", "gives", "take", "takes", "make", "makes", "see", "sees", "look",
    "stand", "stands", "run", "runs", "hold", "holds", "keep", "keeps",
    "into", "across", "over", "under", "through", "from", "toward", "against",
    "upon", "before", "after", "until", "ere", "while",
    "but", "yet", "however", "though", "if", "for", "therefore", "thus", "so",
}

ATTACH_FORWARD = {
    "the", "a", "an", "this", "that", "these", "those",
    "my", "thy", "our", "your", "his", "her", "their",
}


def fetch_tiny_shakespeare(cache_path: str = "temp/tiny_shakespeare.txt") -> str:
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    try:
        req = urllib.request.Request(TINY_SHAKESPEARE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            text = resp.read().decode("utf-8")
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[Download] Fetched Tiny Shakespeare ({len(text):,} chars) from nanoGPT source.")
        return text
    except Exception as e:
        print(f"[Offline Fallback] Using built-in Tiny Shakespeare excerpt ({e}).")
        return OFFLINE_SHAKESPEARE_SAMPLE


def extract_dramatic_utterances(raw_text: str, max_utterances: int = 80) -> List[Tuple[str, str]]:
    utterances: List[Tuple[str, str]] = []
    current_speaker = "Narrator"

    blocks = raw_text.strip().split("\n\n")
    for block in blocks:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue

        if lines[0].endswith(":") and len(lines[0]) < 35:
            current_speaker = lines[0][:-1]
            speech = " ".join(lines[1:])
        else:
            speech = " ".join(lines)

        raw_sentences = re.split(r"(?<=[.!?;])\s+", speech)
        for sent in raw_sentences:
            cleaned = re.sub(r"\s+", " ", sent).strip()
            words = cleaned.split()
            if 4 <= len(words) <= 22:
                utterances.append((current_speaker, cleaned))
                if len(utterances) >= max_utterances:
                    return utterances
    return utterances


def segment_to_spot_flow(speaker: str, sentence: str) -> Dict:
    raw_tokens = sentence.split()
    segments: List[Dict[str, str]] = []

    current_type = None
    current_words: List[str] = []

    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        norm = re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", tok).lower()

        if norm in ATTACH_FORWARD and i + 1 < len(raw_tokens):
            next_norm = re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", raw_tokens[i + 1]).lower()
            assigned_type = "FLOW" if next_norm in FLOW_MARKERS else "GRAB"
        elif norm in FLOW_MARKERS:
            assigned_type = "FLOW"
        else:
            assigned_type = "GRAB"

        if assigned_type == current_type:
            current_words.append(tok)
        else:
            if current_type and current_words:
                segments.append({"type": current_type, "text": " ".join(current_words)})
            current_type = assigned_type
            current_words = [tok]

        if tok.endswith(":") and i < len(raw_tokens) - 1:
            segments.append({"type": current_type, "text": " ".join(current_words)})
            segments.append({"type": "STOP", "text": "[STOP-RESET]"})
            current_type = None
            current_words = []

        i += 1

    if current_type and current_words:
        segments.append({"type": current_type, "text": " ".join(current_words)})
    segments.append({"type": "STOP", "text": "[STOP-RESET]"})

    sig_parts: List[str] = []
    max_grabs = 0
    cur_grabs = 0

    for seg in segments:
        if seg["type"] == "STOP":
            sig_parts.append("[STOP-RESET]")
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
    }


def build_shakespeare_spot_flow_dataset(
    csv_out: str = "generated/shakespeare_spot_flow_train.csv",
    jsonl_out: str = "generated/shakespeare_spot_flow_train.jsonl",
    max_utterances: int = 80,
):
    raw_text = fetch_tiny_shakespeare()
    utterances = extract_dramatic_utterances(raw_text, max_utterances=max_utterances)
    records = [segment_to_spot_flow(spk, sent) for spk, sent in utterances]

    headers = [
        "TrialID",
        "SourceCorpus",
        "SpeakerAnchor",
        "Sentence",
        "MaxGrabsPerPulse",
        "HumanPulseSignature",
    ]
    with open(csv_out, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for idx, rec in enumerate(records, start=1):
            writer.writerow([
                f"SHAK-{idx:03d}",
                "karpathy/nanoGPT/tinyshakespeare",
                rec["speaker"],
                rec["sentence"],
                rec["maxGrabsPerPulse"],
                rec["pulseSignature"],
            ])

    with open(jsonl_out, mode="w", encoding="utf-8") as f:
        for idx, rec in enumerate(records, start=1):
            payload = {"id": f"SHAK-{idx:03d}", **rec}
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    mean_grabs = sum(r["maxGrabsPerPulse"] for r in records) / max(len(records), 1)
    print(f"[Done] Generated {len(records)} Shakespeare Spot/Flow training samples.")
    print(f"[Metric] Mean Grabs per Pulse across corpus: {mean_grabs:.2f} (Working-memory hypothesis: 2-4)")
    print(f"[Files] Wrote '{csv_out}' and '{jsonl_out}'.")

    print("\n=== Sample Shakespeare Spot [Grab] & Flow Pulses ===")
    for rec in records[:5]:
        print("  Speaker [" + rec["speaker"] + "]: " + rec["sentence"])
        print("    -> " + rec["pulseSignature"] + f" (MaxGrabs={rec['maxGrabsPerPulse']})")


if __name__ == "__main__":
    build_shakespeare_spot_flow_dataset()
