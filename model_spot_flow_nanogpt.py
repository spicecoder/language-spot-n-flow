"""
model_spot_flow_nanogpt.py
--------------------------
Drop-in modification of Andrej Karpathy's `nanoGPT/model.py` replacing standard
triangular causal self-attention with:
  1. Pulse-Bounded Attention Mask (`M_pulse`):
     - Full causal attention inside the active cognitive pulse P_k.
     - Past pulses (m < k) are visible ONLY via their `[STOP_m]` summary tokens;
       raw internal tokens of finished sentences are masked out (-inf).
  2. Spot [Grab] & Flow Compression Gate (`SpotFlowCompressionGate`):
     - At every `[STOP_k]` token, separates `GRAB` anchors (`r_t -> 1`) from
       `FLOW` operators (`r_t -> 0`) and compresses the pulse into a single
       invariant vector `g_k` at `[STOP_k]`.
  3. Autoregressive Working-Memory Reset (`generate_with_pulse_reset`):
     - Physically evicts intermediate Key/Value vectors from the KV-cache at
       every `[STOP]` boundary, retaining only 1 Compressed Grab per completed
       sentence.

Includes a complete training & generation smoke test on
`shakespeare_spot_flow_train.jsonl` (with built-in fallback if run standalone).
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class SpotFlowGPTConfig:
    block_size: int = 128
    vocab_size: int = 512
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0
    bias: bool = False
    stop_token_id: int = 2
    grab_loss_weight: float = 1.5


@dataclass
class LayerPulseKVCache:
    """Per-layer working-memory KV-cache supporting [STOP] eviction."""
    compressed_k: Optional[torch.Tensor] = None
    compressed_v: Optional[torch.Tensor] = None
    active_k: Optional[torch.Tensor] = None
    active_v: Optional[torch.Tensor] = None


def build_pulse_bounded_mask(
    pulse_ids: torch.Tensor,
    stop_mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Builds M_pulse [B, 1, T, T]:
      - 0.0  if j <= i and (pulse_ids[j] == pulse_ids[i] or stop_mask[j] is True)
      - -inf otherwise (raw tokens of past completed pulses are evicted/masked)
    """
    bsz, seq_len = pulse_ids.shape
    device = pulse_ids.device

    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)

    causal_ok = k_idx <= q_idx
    q_pulse = pulse_ids.unsqueeze(2)
    k_pulse = pulse_ids.unsqueeze(1)

    same_pulse = q_pulse == k_pulse
    past_stop_summary = (k_pulse < q_pulse) & stop_mask.unsqueeze(1)

    allowed = (causal_ok & (same_pulse | past_stop_summary)).unsqueeze(1)
    mask = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    return mask.masked_fill(~allowed, float("-inf"))


class LayerNorm(nn.Module):
    """nanoGPT LayerNorm with optional bias."""

    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(input_tensor, self.weight.shape, self.weight, self.bias, 1e-5)


class SpotFlowCompressionGate(nn.Module):
    """
    Separates Spot [Grab] anchors from Flow directional vectors inside pulse P_k
    and compresses them into a single invariant vector g_k at [STOP_k].
    """

    def __init__(self, n_embd: int, bias: bool = False):
        super().__init__()
        self.router = nn.Linear(n_embd, 1, bias=bias)
        self.w_grab = nn.Linear(n_embd, n_embd, bias=bias)
        self.w_flow = nn.Linear(n_embd, n_embd, bias=bias)
        self.norm = LayerNorm(n_embd, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.router(x).squeeze(-1)  # [B, T]
        router_probs = torch.sigmoid(router_logits).unsqueeze(-1)  # [B, T, 1]
        out = x.clone()

        for b in range(x.size(0)):
            stop_positions = torch.nonzero(stop_mask[b], as_tuple=False).squeeze(-1)
            for stop_pos in stop_positions.tolist():
                pid = pulse_ids[b, stop_pos]
                in_pulse = pulse_ids[b, : stop_pos + 1] == pid
                h_slice = x[b, : stop_pos + 1][in_pulse]
                r_slice = router_probs[b, : stop_pos + 1][in_pulse]

                w_g = r_slice / (r_slice.sum() + 1e-6)
                w_f = (1.0 - r_slice) / ((1.0 - r_slice).sum() + 1e-6)

                h_grab = (w_g * h_slice).sum(dim=0)
                h_flow = (w_f * h_slice).sum(dim=0)

                g_k = self.norm(self.w_grab(h_grab) + torch.tanh(self.w_flow(h_flow)) * h_grab)
                out[b, stop_pos] = g_k

        return out, router_logits


class PulseCausalSelfAttention(nn.Module):
    """
    Modified nanoGPT `CausalSelfAttention` enforcing `M_pulse` during training
    and physical KV-cache eviction at `[STOP]` boundaries during generation.
    """

    def __init__(self, config: SpotFlowGPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.compression_gate = SpotFlowCompressionGate(config.n_embd, bias=config.bias)

    def forward(
        self,
        x: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        head_dim = C // self.n_head

        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        m_pulse = build_pulse_bounded_mask(pulse_ids, stop_mask, dtype=q.dtype)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        att = att + m_pulse
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        y_compressed, router_logits = self.compression_gate(y, pulse_ids, stop_mask)
        return y_compressed, router_logits

    @torch.no_grad()
    def step_kv_reset(
        self,
        x_step: torch.Tensor,
        is_stop: bool,
        cache: LayerPulseKVCache,
        active_pulse_states: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, LayerPulseKVCache, List[torch.Tensor]]:
        """
        Single-token inference step with physical KV-cache eviction at [STOP].
        """
        B, _, C = x_step.size()
        head_dim = C // self.n_head

        q, k_new, v_new = self.c_attn(x_step).split(self.n_embd, dim=2)
        q = q.view(B, 1, self.n_head, head_dim).transpose(1, 2)
        k_new = k_new.view(B, 1, self.n_head, head_dim).transpose(1, 2)
        v_new = v_new.view(B, 1, self.n_head, head_dim).transpose(1, 2)

        if cache.active_k is None:
            cache.active_k = k_new
            cache.active_v = v_new
        else:
            cache.active_k = torch.cat([cache.active_k, k_new], dim=2)
            cache.active_v = torch.cat([cache.active_v, v_new], dim=2)

        if cache.compressed_k is not None:
            k_vis = torch.cat([cache.compressed_k, cache.active_k], dim=2)
            v_vis = torch.cat([cache.compressed_v, cache.active_v], dim=2)
        else:
            k_vis = cache.active_k
            v_vis = cache.active_v

        att = (q @ k_vis.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        att = F.softmax(att, dim=-1)
        y = (att @ v_vis).transpose(1, 2).contiguous().view(B, 1, C)
        y = self.c_proj(y)

        active_pulse_states.append(y)

        if is_stop:
            pulse_seq = torch.cat(active_pulse_states, dim=1)
            L = pulse_seq.size(1)
            dummy_pids = torch.zeros((B, L), dtype=torch.long, device=pulse_seq.device)
            dummy_stop = torch.zeros((B, L), dtype=torch.bool, device=pulse_seq.device)
            dummy_stop[:, -1] = True

            compressed_seq, _ = self.compression_gate(pulse_seq, dummy_pids, dummy_stop)
            g_k = compressed_seq[:, -1:, :]

            # Compute Compressed Grab K/V entry for future pulses
            _, k_stop, v_stop = self.c_attn(g_k).split(self.n_embd, dim=2)
            k_stop = k_stop.view(B, 1, self.n_head, head_dim).transpose(1, 2)
            v_stop = v_stop.view(B, 1, self.n_head, head_dim).transpose(1, 2)

            if cache.compressed_k is None:
                cache.compressed_k = k_stop
                cache.compressed_v = v_stop
            else:
                cache.compressed_k = torch.cat([cache.compressed_k, k_stop], dim=2)
                cache.compressed_v = torch.cat([cache.compressed_v, v_stop], dim=2)

            # Evict raw tokens of the completed pulse from working memory
            cache.active_k = None
            cache.active_v = None
            active_pulse_states = []
            y = g_k

        return y, cache, active_pulse_states


class MLP(nn.Module):
    def __init__(self, config: SpotFlowGPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class PulseBlock(nn.Module):
    def __init__(self, config: SpotFlowGPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = PulseCausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, router_logits = self.attn(self.ln_1(x), pulse_ids, stop_mask)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, router_logits

    @torch.no_grad()
    def step_kv_reset(
        self,
        x_step: torch.Tensor,
        is_stop: bool,
        cache: LayerPulseKVCache,
        active_pulse_states: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, LayerPulseKVCache, List[torch.Tensor]]:
        attn_out, cache, active_pulse_states = self.attn.step_kv_reset(
            self.ln_1(x_step), is_stop, cache, active_pulse_states
        )
        x_step = x_step + attn_out
        x_step = x_step + self.mlp(self.ln_2(x_step))
        return x_step, cache, active_pulse_states


class SpotFlowNanoGPT(nn.Module):
    """
    nanoGPT model modified to process language as Spot [Grab], Flow, and
    [STOP-RESET] bounded pulses.
    """

    def __init__(self, config: SpotFlowGPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([PulseBlock(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying as in nanoGPT
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        role_labels: Optional[torch.Tensor] = None,
        role_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Sequence length {t} exceeds block_size {self.config.block_size}"

        pos = torch.arange(0, t, dtype=torch.long, device=device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))

        router_logits_all = []
        for block in self.transformer.h:
            x, r_logits = block(x, pulse_ids, stop_mask)
            router_logits_all.append(r_logits)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
            loss = lm_loss

            if role_labels is not None and role_valid is not None and role_valid.any():
                mean_router_logits = torch.stack(router_logits_all, dim=0).mean(dim=0)
                role_loss = F.binary_cross_entropy_with_logits(
                    mean_router_logits[role_valid],
                    role_labels[role_valid],
                )
                loss = lm_loss + self.config.grab_loss_weight * role_loss

        return logits, loss

    @torch.no_grad()
    def generate_with_pulse_reset(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 18,
        temperature: float = 0.7,
    ) -> Tuple[List[int], List[int]]:
        """
        Generates tokens step-by-step while tracking active KV-cache size
        before and after every [STOP] working-memory reset.
        """
        self.eval()
        device = next(self.parameters()).device
        caches = [LayerPulseKVCache() for _ in range(self.config.n_layer)]
        layer_buffers: List[List[torch.Tensor]] = [[] for _ in range(self.config.n_layer)]

        generated = list(prompt_ids)
        kv_size_trace: List[int] = []

        # Process prompt tokens sequentially through the pulse KV-cache
        for pos_idx, tok_id in enumerate(prompt_ids):
            x_step = self.transformer.wte(torch.tensor([[tok_id]], device=device)) + self.transformer.wpe(
                torch.tensor([pos_idx % self.config.block_size], device=device)
            )
            is_stop = tok_id == self.config.stop_token_id
            for l_idx, block in enumerate(self.transformer.h):
                x_step, caches[l_idx], layer_buffers[l_idx] = block.step_kv_reset(
                    x_step, is_stop, caches[l_idx], layer_buffers[l_idx]
                )
            c0 = caches[0]
            kv_size_trace.append(
                (0 if c0.compressed_k is None else c0.compressed_k.size(2))
                + (0 if c0.active_k is None else c0.active_k.size(2))
            )

        # Autoregressive generation with physical reset at [STOP]
        for step in range(max_new_tokens):
            pos_idx = (len(generated) - 1) % self.config.block_size
            x_norm = self.transformer.ln_f(x_step)
            logits = self.lm_head(x_norm)[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            next_tok = int(torch.multinomial(probs, num_samples=1).item())
            generated.append(next_tok)

            next_pos = len(generated) - 1
            x_step = self.transformer.wte(torch.tensor([[next_tok]], device=device)) + self.transformer.wpe(
                torch.tensor([next_pos % self.config.block_size], device=device)
            )
            is_stop = next_tok == self.config.stop_token_id
            for l_idx, block in enumerate(self.transformer.h):
                x_step, caches[l_idx], layer_buffers[l_idx] = block.step_kv_reset(
                    x_step, is_stop, caches[l_idx], layer_buffers[l_idx]
                )
            c0 = caches[0]
            kv_size_trace.append(
                (0 if c0.compressed_k is None else c0.compressed_k.size(2))
                + (0 if c0.active_k is None else c0.active_k.size(2))
            )

        return generated, kv_size_trace


# ==============================================================================
# TRAINING & GENERATION SMOKE TEST ON `shakespeare_spot_flow_train.jsonl`
# ==============================================================================

def load_shakespeare_jsonl(jsonl_path: str) -> List[Dict]:
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if records:
            print(f"[Data] Loaded {len(records)} Shakespeare pulse records from '{jsonl_path}'.")
            return records

    print(f"[Data] '{jsonl_path}' not found—using built-in Shakespeare pulse records.")
    return [
        {
            "speaker": "First Citizen",
            "segments": [
                {"type": "FLOW", "text": "Before"},
                {"type": "GRAB", "text": "we"},
                {"type": "FLOW", "text": "proceed"},
                {"type": "GRAB", "text": "any further,"},
                {"type": "FLOW", "text": "hear"},
                {"type": "GRAB", "text": "me"},
                {"type": "FLOW", "text": "speak."},
                {"type": "STOP", "text": "[STOP-RESET]"},
            ],
        },
        {
            "speaker": "First Citizen",
            "segments": [
                {"type": "GRAB", "text": "You"},
                {"type": "FLOW", "text": "are"},
                {"type": "GRAB", "text": "all"},
                {"type": "FLOW", "text": "resolved rather to die than to famish?"},
                {"type": "STOP", "text": "[STOP-RESET]"},
            ],
        },
        {
            "speaker": "First Citizen",
            "segments": [
                {"type": "GRAB", "text": "First, you"},
                {"type": "FLOW", "text": "know"},
                {"type": "GRAB", "text": "Caius Marcius"},
                {"type": "FLOW", "text": "is"},
                {"type": "GRAB", "text": "chief enemy to the people."},
                {"type": "STOP", "text": "[STOP-RESET]"},
            ],
        },
    ]


def build_pulse_corpus(records: List[Dict], block_size: int = 128):
    vocab = {"<pad>": 0, "<unk>": 1, "[STOP]": 2}
    stream_tokens: List[int] = []
    stream_pulses: List[int] = []
    stream_stops: List[bool] = []
    stream_roles: List[float] = []
    stream_valid: List[bool] = []

    pulse_counter = 0
    for rec in records:
        for seg in rec["segments"]:
            if seg["type"] == "STOP":
                stream_tokens.append(vocab["[STOP]"])
                stream_pulses.append(pulse_counter)
                stream_stops.append(True)
                stream_roles.append(-1.0)
                stream_valid.append(False)
                pulse_counter += 1
            else:
                role_val = 1.0 if seg["type"] == "GRAB" else 0.0
                for w in seg["text"].split():
                    key = w.lower()
                    if key not in vocab:
                        vocab[key] = len(vocab)
                    stream_tokens.append(vocab[key])
                    stream_pulses.append(pulse_counter)
                    stream_stops.append(False)
                    stream_roles.append(role_val)
                    stream_valid.append(True)

    inv_vocab = {idx: tok for tok, idx in vocab.items()}

    # Slice into contiguous block_size windows preserving pulse boundaries
    chunks = []
    for start in range(0, max(1, len(stream_tokens) - block_size), block_size // 2):
        end = min(start + block_size + 1, len(stream_tokens))
        if end - start < 8:
            continue
        x_ids = torch.tensor(stream_tokens[start : end - 1], dtype=torch.long)
        y_ids = torch.tensor(stream_tokens[start + 1 : end], dtype=torch.long)
        p_ids = torch.tensor(stream_pulses[start : end - 1], dtype=torch.long)
        s_msk = torch.tensor(stream_stops[start : end - 1], dtype=torch.bool)
        r_lbl = torch.tensor(stream_roles[start : end - 1], dtype=torch.float32)
        r_vld = torch.tensor(stream_valid[start : end - 1], dtype=torch.bool)
        chunks.append((x_ids, y_ids, p_ids, s_msk, r_lbl, r_vld))

    return vocab, inv_vocab, chunks


def run_nanogpt_spot_flow_training(jsonl_path: str = "generated/shakespeare_spot_flow_train.jsonl"):
    torch.manual_seed(1337)
    records = load_shakespeare_jsonl(jsonl_path)
    vocab, inv_vocab, chunks = build_pulse_corpus(records, block_size=96)

    config = SpotFlowGPTConfig(
        block_size=96,
        vocab_size=len(vocab),
        n_layer=3,
        n_head=4,
        n_embd=64,
        dropout=0.0,
        bias=False,
        stop_token_id=vocab["[STOP]"],
    )
    model = SpotFlowNanoGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    print(f"[nanoGPT] Initialized SpotFlowNanoGPT (vocab={len(vocab)}, windows={len(chunks)})")
    for epoch in range(1, 31):
        model.train()
        epoch_loss = 0.0
        for x_ids, y_ids, p_ids, s_msk, r_lbl, r_vld in chunks:
            optimizer.zero_grad()
            _, loss = model(
                x_ids.unsqueeze(0),
                p_ids.unsqueeze(0),
                s_msk.unsqueeze(0),
                targets=y_ids.unsqueeze(0),
                role_labels=r_lbl.unsqueeze(0),
                role_valid=r_vld.unsqueeze(0),
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if epoch == 1 or epoch % 10 == 0:
            print(f"  Epoch {epoch:02d}/30 | Joint LM + Spot/Flow Loss: {epoch_loss / len(chunks):.4f}")

    # Autoregressive generation verifying KV-cache eviction at [STOP]
    prompt_words = ["caius", "marcius", "is"]
    prompt_ids = [vocab.get(w, vocab["<unk>"]) for w in prompt_words]
    gen_ids, kv_trace = model.generate_with_pulse_reset(prompt_ids, max_new_tokens=16, temperature=0.5)

    print("\n=== Autoregressive Generation & [STOP] Working-Memory KV-Cache Trace ===")
    for tok_id, kv_len in zip(gen_ids, kv_trace):
        tok_str = inv_vocab.get(tok_id, "<unk>")
        reset_note = " <-- [STOP] KV-CACHE EVICTED (Compressed Grab Retained)" if tok_str == "[STOP]" else ""
        print(f"  Token: {tok_str:16s} | Active+Compressed KV Cache Entries: {kv_len:2d}{reset_note}")


if __name__ == "__main__":
    run_nanogpt_spot_flow_training()
