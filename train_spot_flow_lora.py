"""
train_spot_flow_lora.py
-----------------------
PyTorch LoRA Fine-Tuning & Calibration Loop for Spot [Grab] & Flow Attention.

Ingests the empirical CSV dataset exported by your ReactJS Blind Lab
(`spot-flow-lab-data.csv`), parses the human-annotated `HumanPulseSignature`
(`GRAB`, `FLOW`, and `[STOP-RESET]` boundaries), injects low-rank LoRA adapters
into attention projections (`q_proj`, `v_proj`), and jointly trains:
  1. The `SpotFlowCompressionGate` binary router (`r_t -> 1` for GRAB, `0` for FLOW).
  2. Pulse-bounded language modeling / reconstruction loss under `M_pulse`.

Runs standalone out-of-the-box with a synthetic fallback sample if
`spot-flow-lab-data.csv` is not yet present in the working directory.
"""

import csv
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass
class AnnotatedPulseSample:
    sentence: str
    tokens: List[str]
    pulse_ids: List[int]
    stop_mask: List[bool]
    role_labels: List[float]
    role_valid: List[bool]


def parse_human_signature(signature: str) -> AnnotatedPulseSample:
    """
    Parses the ReactJS app's `HumanPulseSignature` column, e.g.:
      "[GRAB: The wolf] -> [FLOW: lunged across] -> [GRAB: the snow.] -> [STOP-RESET]"
    """
    parts = [p.strip() for p in signature.split("->") if p.strip()]
    tokens: List[str] = []
    pulse_ids: List[int] = []
    stop_mask: List[bool] = []
    role_labels: List[float] = []
    role_valid: List[bool] = []
    raw_words: List[str] = []

    current_pulse = 0

    for part in parts:
        if part == "[STOP-RESET]":
            stop_tok = f"[STOP_{current_pulse}]"
            tokens.append(stop_tok)
            pulse_ids.append(current_pulse)
            stop_mask.append(True)
            role_labels.append(-1.0)
            role_valid.append(False)
            current_pulse += 1
        else:
            match = re.match(r"^\[(GRAB|FLOW):\s*(.+)\]$", part)
            if not match:
                continue
            tag_type, span_text = match.group(1), match.group(2)
            words = span_text.strip().split()
            label_val = 1.0 if tag_type == "GRAB" else 0.0

            for w in words:
                raw_words.append(w)
                tokens.append(w)
                pulse_ids.append(current_pulse)
                stop_mask.append(False)
                role_labels.append(label_val)
                role_valid.append(True)

    if not stop_mask or not stop_mask[-1]:
        tokens.append(f"[STOP_{current_pulse}]")
        pulse_ids.append(current_pulse)
        stop_mask.append(True)
        role_labels.append(-1.0)
        role_valid.append(False)

    return AnnotatedPulseSample(
        sentence=" ".join(raw_words),
        tokens=tokens,
        pulse_ids=pulse_ids,
        stop_mask=stop_mask,
        role_labels=role_labels,
        role_valid=role_valid,
    )


def load_lab_csv(csv_path: str) -> List[AnnotatedPulseSample]:
    samples: List[AnnotatedPulseSample] = []

    if os.path.exists(csv_path):
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sig = row.get("HumanPulseSignature", "").strip()
                if sig and ("[GRAB:" in sig or "[FLOW:" in sig):
                    samples.append(parse_human_signature(sig))
        if samples:
            print(f"[Data] Loaded {len(samples)} human-annotated trials from '{csv_path}'.")
            return samples

    print(f"[Data] '{csv_path}' not found—using 6 built-in seed trials across Tiers 1-5.")
    seed_signatures = [
        "[GRAB: The wolf] -> [FLOW: lunged across] -> [GRAB: the snow.] -> [STOP-RESET]",
        "[GRAB: Cold rain] -> [FLOW: turned] -> [GRAB: the dry dust] -> [FLOW: into] -> [GRAB: thick mud.] -> [STOP-RESET]",
        "[GRAB: A heavy branch] -> [FLOW: hangs over] -> [GRAB: the narrow path.] -> [STOP-RESET]",
        "[GRAB: The barking dog] -> [FLOW: scared] -> [GRAB: the birds] -> [FLOW: away.] -> [STOP-RESET]",
        "[GRAB: the earth] -> [FLOW: moves] -> [STOP-RESET] -> [FLOW: but] -> [GRAB: the energy] -> [FLOW: is] -> [GRAB: its mass] -> [FLOW: multiplied by] -> [GRAB: velocity of light.] -> [STOP-RESET]",
        "[GRAB: a heavy branch] -> [FLOW: hangs over] -> [GRAB: the path] -> [STOP-RESET] -> [GRAB: the wind] -> [FLOW: blows hard] -> [STOP-RESET] -> [GRAB: the wood] -> [FLOW: snaps] -> [STOP-RESET]",
    ]
    for sig in seed_signatures:
        samples.append(parse_human_signature(sig))
    return samples


class SpotFlowDataset(Dataset):
    def __init__(self, samples: List[AnnotatedPulseSample], vocab: Dict[str, int]):
        self.samples = samples
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        input_ids = [self.vocab.get(tok.lower(), self.vocab["<unk>"]) for tok in s.tokens]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "pulse_ids": torch.tensor(s.pulse_ids, dtype=torch.long),
            "stop_mask": torch.tensor(s.stop_mask, dtype=torch.bool),
            "role_labels": torch.tensor(s.role_labels, dtype=torch.float32),
            "role_valid": torch.tensor(s.role_valid, dtype=torch.bool),
        }


def build_vocab(samples: List[AnnotatedPulseSample]) -> Dict[str, int]:
    vocab = {"<pad>": 0, "<unk>": 1, "<stop>": 2}
    for s in samples:
        for tok in s.tokens:
            key = "<stop>" if tok.startswith("[STOP_") else tok.lower()
            if key not in vocab:
                vocab[key] = len(vocab)
    return vocab


def collate_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].size(0) for item in batch)
    bsz = len(batch)

    input_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    pulse_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    stop_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    role_labels = torch.full((bsz, max_len), -1.0, dtype=torch.float32)
    role_valid = torch.zeros((bsz, max_len), dtype=torch.bool)
    pad_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i, item in enumerate(batch):
        L = item["input_ids"].size(0)
        input_ids[i, :L] = item["input_ids"]
        pulse_ids[i, :L] = item["pulse_ids"]
        stop_mask[i, :L] = item["stop_mask"]
        role_labels[i, :L] = item["role_labels"]
        role_valid[i, :L] = item["role_valid"]
        pad_mask[i, :L] = True

    return {
        "input_ids": input_ids,
        "pulse_ids": pulse_ids,
        "stop_mask": stop_mask,
        "role_labels": role_labels,
        "role_valid": role_valid,
        "pad_mask": pad_mask,
    }


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.scaling = alpha / rank

        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.scaling * self.lora_B(self.lora_A(x))


def build_pulse_bounded_mask(
    pulse_ids: torch.Tensor,
    stop_mask: torch.Tensor,
    pad_mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    bsz, seq_len = pulse_ids.shape
    device = pulse_ids.device

    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)

    causal_ok = k_idx <= q_idx
    q_pulse = pulse_ids.unsqueeze(2)
    k_pulse = pulse_ids.unsqueeze(1)

    same_pulse = q_pulse == k_pulse
    past_stop_summary = (k_pulse < q_pulse) & stop_mask.unsqueeze(1)
    valid_key = pad_mask.unsqueeze(1)

    allowed = (causal_ok & valid_key & (same_pulse | past_stop_summary)).unsqueeze(1)
    mask = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    return mask.masked_fill(~allowed, float("-inf"))


class SpotFlowCompressionGate(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.spot_flow_router = nn.Linear(hidden_dim, 1)
        self.w_grab = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_flow = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.spot_flow_router(hidden_states).squeeze(-1)
        router_probs = torch.sigmoid(router_logits).unsqueeze(-1)
        updated_states = hidden_states.clone()

        for b in range(hidden_states.size(0)):
            stop_positions = torch.nonzero(stop_mask[b], as_tuple=False).squeeze(-1)
            for stop_pos in stop_positions.tolist():
                target_pulse = pulse_ids[b, stop_pos]
                in_pulse = pulse_ids[b, : stop_pos + 1] == target_pulse
                pulse_h = hidden_states[b, : stop_pos + 1][in_pulse]
                r_t = router_probs[b, : stop_pos + 1][in_pulse]

                grab_w = r_t / (r_t.sum() + 1e-6)
                flow_w = (1.0 - r_t) / ((1.0 - r_t).sum() + 1e-6)

                h_grab = (grab_w * pulse_h).sum(dim=0)
                h_flow = (flow_w * pulse_h).sum(dim=0)

                g_k = self.norm(
                    self.w_grab(h_grab) + torch.tanh(self.w_flow(h_flow)) * h_grab
                )
                updated_states[b, stop_pos] = g_k

        return updated_states, router_logits


class LoRAPulseTransformer(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int = 64, num_heads: int = 4, lora_rank: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.pos_emb = nn.Embedding(128, hidden_dim)
        for p in self.token_emb.parameters():
            p.requires_grad = False
        for p in self.pos_emb.parameters():
            p.requires_grad = False

        base_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        base_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        base_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        base_o = nn.Linear(hidden_dim, hidden_dim, bias=False)
        for layer in (base_k, base_o):
            for p in layer.parameters():
                p.requires_grad = False

        self.q_proj = LoRALinear(base_q, rank=lora_rank, alpha=8.0)
        self.k_proj = base_k
        self.v_proj = LoRALinear(base_v, rank=lora_rank, alpha=8.0)
        self.o_proj = base_o

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.compression_gate = SpotFlowCompressionGate(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)

        x = self.token_emb(input_ids) + self.pos_emb(positions)
        h = self.norm1(x)

        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        m_pulse = build_pulse_bounded_mask(pulse_ids, stop_mask, pad_mask, dtype=q.dtype)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + m_pulse
        attn = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)

        x = x + self.o_proj(attn_out)
        x_compressed, router_logits = self.compression_gate(x, pulse_ids, stop_mask)
        lm_logits = self.lm_head(x_compressed)
        return lm_logits, router_logits


def train_spot_flow_lora(
    csv_path: str = "spot-flow-lab-data.csv",
    epochs: int = 35,
    batch_size: int = 2,
    lr: float = 3e-3,
    router_loss_weight: float = 2.0,
    checkpoint_out: str = "spot_flow_lora_adapter.pt",
):
    torch.manual_seed(42)
    samples = load_lab_csv(csv_path)
    vocab = build_vocab(samples)

    dataset = SpotFlowDataset(samples, vocab)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)

    model = LoRAPulseTransformer(vocab_size=len(vocab), hidden_dim=64, num_heads=4, lora_rank=4)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Model] Total Params: {total_params:,} | "
        f"Trainable (LoRA + CompressionGate): {trainable_params:,} "
        f"({100.0 * trainable_params / total_params:.1f}%)"
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    print("\n=== Starting LoRA Fine-Tuning on Human Spot [Grab] & Flow Annotations ===")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct_roles = 0
        total_roles = 0

        for batch in loader:
            optimizer.zero_grad()
            lm_logits, router_logits = model(
                batch["input_ids"],
                batch["pulse_ids"],
                batch["stop_mask"],
                batch["pad_mask"],
            )

            valid_mask = batch["role_valid"]
            if valid_mask.any():
                role_loss = F.binary_cross_entropy_with_logits(
                    router_logits[valid_mask],
                    batch["role_labels"][valid_mask],
                )
                preds = (torch.sigmoid(router_logits[valid_mask]) >= 0.5).float()
                correct_roles += int((preds == batch["role_labels"][valid_mask]).sum().item())
                total_roles += int(valid_mask.sum().item())
            else:
                role_loss = torch.tensor(0.0)

            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = batch["input_ids"][:, 1:].contiguous()
            shift_pad = batch["pad_mask"][:, 1:].contiguous()

            if shift_pad.any():
                lm_loss = F.cross_entropy(
                    shift_logits[shift_pad],
                    shift_labels[shift_pad],
                )
            else:
                lm_loss = torch.tensor(0.0)

            loss = router_loss_weight * role_loss + lm_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            acc = 100.0 * correct_roles / max(total_roles, 1)
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"Combined Loss: {total_loss / len(loader):.4f} | "
                f"Grab/Flow Router Accuracy: {acc:.1f}%"
            )

    trainable_state = {
        k: v for k, v in model.state_dict().items()
        if any(tag in k for tag in ("lora_", "compression_gate", "lm_head"))
    }
    torch.save({"vocab": vocab, "adapter_state_dict": trainable_state}, checkpoint_out)
    print(f"\n[Saved] Lightweight adapter checkpoint written to '{checkpoint_out}'.")

    model.eval()
    test_sample = samples[-2]
    test_batch = collate_batch([dataset[len(samples) - 2]])
    with torch.no_grad():
        _, logits = model(
            test_batch["input_ids"],
            test_batch["pulse_ids"],
            test_batch["stop_mask"],
            test_batch["pad_mask"],
        )
        probs = torch.sigmoid(logits[0]).tolist()

    print("\n=== Post-Training Inference Check (Multi-Pulse Sentence) ===")
    for tok, pid, is_stop, p_grab, gold in zip(
        test_sample.tokens,
        test_sample.pulse_ids,
        test_sample.stop_mask,
        probs,
        test_sample.role_labels,
    ):
        if is_stop:
            print(f"  {tok:18s} | Pulse {pid} | [STOP-RESET -> Compress & Evict KV-Cache]")
        else:
            pred_label = "GRAB" if p_grab >= 0.5 else "FLOW"
            gold_label = "GRAB" if gold == 1.0 else "FLOW"
            print(
                f"  {tok:18s} | Pulse {pid} | Pred: {pred_label} ({p_grab:.2f}) | Human Gold: {gold_label}"
            )


if __name__ == "__main__":
    train_spot_flow_lora()
