"""
PulseResetAttention.py
----------------------
PyTorch Reference Implementation of Pulse-Bounded Attention (M_pulse),
Asymmetric Spot [Grab] & Flow Pooling, and [STOP] Working-Memory KV-Cache Reset.

Architecture Overview:
1. Pulse-Bounded Attention Mask (M_pulse):
   - Tokens inside an active pulse P_k attend causally to all tokens within P_k.
   - Tokens inside P_k attend ONLY to the [STOP_m] summary tokens of completed
     earlier pulses (m < k); raw tokens of past pulses are masked out (-inf).
2. Spot [Grab] & Flow Compression Gate:
   - At each [STOP_k] boundary token, a learned Grab/Flow router separates static
     observational anchors (Spot/Grab) from directional operators (Flow).
   - Projects the pulse into a single Compressed Grab vector g_k that overwrites
     the [STOP_k] hidden state.
3. Working-Memory Reset (KV-Cache Eviction):
   - During autoregressive or multi-pulse inference, once [STOP_k] is computed,
     all intermediate Key/Value vectors of P_k are evicted from the KV-cache,
     retaining only the single Compressed Grab KV entry per completed sentence.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PulseKVCache:
    """
    Working-memory KV-cache supporting physical eviction at [STOP] boundaries.

    Attributes:
        compressed_k: [batch, num_heads, num_completed_pulses, head_dim]
        compressed_v: [batch, num_heads, num_completed_pulses, head_dim]
        active_k:     [batch, num_heads, active_pulse_len, head_dim]
        active_v:     [batch, num_heads, active_pulse_len, head_dim]
    """
    compressed_k: Optional[torch.Tensor] = None
    compressed_v: Optional[torch.Tensor] = None
    active_k: Optional[torch.Tensor] = None
    active_v: Optional[torch.Tensor] = None

    def active_length(self) -> int:
        return 0 if self.active_k is None else self.active_k.size(2)

    def compressed_length(self) -> int:
        return 0 if self.compressed_k is None else self.compressed_k.size(2)

    def total_cached_tokens(self) -> int:
        return self.compressed_length() + self.active_length()


def build_pulse_bounded_mask(
    pulse_ids: torch.Tensor,
    stop_mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Constructs the 2D Pulse-Bounded Attention Mask M_pulse for parallel training
    or multi-sentence prefill.

    Args:
        pulse_ids: [batch, seq_len] integer tensor assigning each token to its
                   pulse index (0, 1, 2, ...).
        stop_mask: [batch, seq_len] boolean tensor where True marks a [STOP_k]
                   boundary token.
        dtype:     Floating-point dtype for additive attention masking.

    Returns:
        mask: [batch, 1, seq_len, seq_len] additive mask (0.0 for allowed,
              -inf for blocked).
    """
    batch_size, seq_len = pulse_ids.shape
    device = pulse_ids.device

    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)

    causal_ok = k_idx <= q_idx

    q_pulse = pulse_ids.unsqueeze(2)
    k_pulse = pulse_ids.unsqueeze(1)
    same_pulse = q_pulse == k_pulse

    past_stop_summary = (k_pulse < q_pulse) & stop_mask.unsqueeze(1)

    allowed = causal_ok & (same_pulse | past_stop_summary)

    additive_mask = torch.zeros((batch_size, 1, seq_len, seq_len), device=device, dtype=dtype)
    additive_mask = additive_mask.masked_fill(~allowed, float("-inf"))
    return additive_mask


class SpotFlowCompressionGate(nn.Module):
    """
    Separates Spot [Grab] anchors from Flow directional operators inside a completed
    pulse P_k and compresses them into a single invariant Grab vector g_k at [STOP_k].
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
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
        batch_size, _, _ = hidden_states.shape
        router_probs = torch.sigmoid(self.spot_flow_router(hidden_states))
        updated_states = hidden_states.clone()

        for b in range(batch_size):
            stop_positions = torch.nonzero(stop_mask[b], as_tuple=False).squeeze(-1)
            for stop_pos in stop_positions.tolist():
                target_pulse = pulse_ids[b, stop_pos]
                in_pulse = pulse_ids[b, : stop_pos + 1] == target_pulse
                pulse_h = hidden_states[b, : stop_pos + 1][in_pulse]
                r_t = router_probs[b, : stop_pos + 1][in_pulse]

                grab_weights = r_t / (r_t.sum() + 1e-6)
                flow_weights = (1.0 - r_t) / ((1.0 - r_t).sum() + 1e-6)

                h_grab = (grab_weights * pulse_h).sum(dim=0)
                h_flow = (flow_weights * pulse_h).sum(dim=0)

                g_k = self.norm(
                    self.w_grab(h_grab) + torch.tanh(self.w_flow(h_flow)) * h_grab
                )
                updated_states[b, stop_pos] = g_k

        return updated_states, router_probs


class PulseResetAttentionBlock(nn.Module):
    """
    Drop-in Transformer Self-Attention + Pulse-Reset Block supporting both:
      1. Parallel training / multi-sentence forward pass with M_pulse masking.
      2. Step-by-step inference with physical KV-cache eviction at [STOP] tokens.
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.compression_gate = SpotFlowCompressionGate(hidden_dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t, _ = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, self.hidden_dim)

    def forward_parallel(
        self,
        x: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = x
        h = self.input_norm(x)

        q = self._split_heads(self.q_proj(h))
        k = self._split_heads(self.k_proj(h))
        v = self._split_heads(self.v_proj(h))

        m_pulse = build_pulse_bounded_mask(pulse_ids, stop_mask, dtype=q.dtype)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + m_pulse
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(self.attn_dropout(attn_weights), v)

        h_out = residual + self.o_proj(self._merge_heads(attn_out))
        h_compressed, router_probs = self.compression_gate(h_out, pulse_ids, stop_mask)
        return h_compressed, attn_weights, router_probs

    @torch.no_grad()
    def step_with_kv_reset(
        self,
        token_emb: torch.Tensor,
        is_stop_token: bool,
        cache: PulseKVCache,
        active_hidden_buffer: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, PulseKVCache, List[torch.Tensor]]:
        residual = token_emb
        h = self.input_norm(token_emb)

        q = self._split_heads(self.q_proj(h))
        k_new = self._split_heads(self.k_proj(h))
        v_new = self._split_heads(self.v_proj(h))

        if cache.active_k is None:
            cache.active_k = k_new
            cache.active_v = v_new
        else:
            cache.active_k = torch.cat([cache.active_k, k_new], dim=2)
            cache.active_v = torch.cat([cache.active_v, v_new], dim=2)

        if cache.compressed_k is not None:
            k_visible = torch.cat([cache.compressed_k, cache.active_k], dim=2)
            v_visible = torch.cat([cache.compressed_v, cache.active_v], dim=2)
        else:
            k_visible = cache.active_k
            v_visible = cache.active_v

        scores = torch.matmul(q, k_visible.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_weights, v_visible)
        out_token = residual + self.o_proj(self._merge_heads(attn_out))

        active_hidden_buffer.append(out_token)

        if is_stop_token:
            pulse_seq = torch.cat(active_hidden_buffer, dim=1)
            b, l, _ = pulse_seq.shape
            dummy_ids = torch.zeros((b, l), dtype=torch.long, device=pulse_seq.device)
            dummy_stop = torch.zeros((b, l), dtype=torch.bool, device=pulse_seq.device)
            dummy_stop[:, -1] = True

            compressed_seq, _ = self.compression_gate(pulse_seq, dummy_ids, dummy_stop)
            g_k = compressed_seq[:, -1:, :]

            g_norm = self.input_norm(g_k)
            k_stop = self._split_heads(self.k_proj(g_norm))
            v_stop = self._split_heads(self.v_proj(g_norm))

            if cache.compressed_k is None:
                cache.compressed_k = k_stop
                cache.compressed_v = v_stop
            else:
                cache.compressed_k = torch.cat([cache.compressed_k, k_stop], dim=2)
                cache.compressed_v = torch.cat([cache.compressed_v, v_stop], dim=2)

            cache.active_k = None
            cache.active_v = None
            active_hidden_buffer = []
            out_token = g_k

        return out_token, cache, active_hidden_buffer


if __name__ == "__main__":
    torch.manual_seed(42)

    tokens = ["The", "wolf", "lunged", "[STOP_0]", "It", "caught", "the", "rabbit", "[STOP_1]"]
    pulse_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]])
    stop_mask = torch.tensor([[False, False, False, True, False, False, False, False, True]])

    hidden_dim = 32
    num_heads = 4
    model = PulseResetAttentionBlock(hidden_dim=hidden_dim, num_heads=num_heads)
    model.eval()

    x = torch.randn(1, len(tokens), hidden_dim)

    out_parallel, attn_weights, router_probs = model.forward_parallel(x, pulse_ids, stop_mask)

    print("=== 1. Parallel M_pulse Attention Verification ===")
    caught_attn = attn_weights[0, :, 5, :].mean(dim=0)
    for idx, (tok, weight) in enumerate(zip(tokens, caught_attn.tolist())):
        status = "VISIBLE" if weight > 0 else "MASKED (-inf)"
        print(f"  Query 'caught' -> Key '{tok:8s}' (Pulse {pulse_ids[0, idx].item()}): "
              f"attn={weight:.4f} [{status}]")

    print("\n=== 2. Autoregressive Working-Memory KV-Cache Reset ===")
    cache = PulseKVCache()
    buffer: List[torch.Tensor] = []

    for idx, tok in enumerate(tokens):
        tok_emb = x[:, idx : idx + 1, :]
        is_stop = bool(stop_mask[0, idx].item())
        _, cache, buffer = model.step_with_kv_reset(tok_emb, is_stop, cache, buffer)
        print(
            f"  Step {idx + 1} ('{tok:8s}') | "
            f"Compressed Grabs Retained: {cache.compressed_length()} | "
            f"Active Pulse Tokens: {cache.active_length()} | "
            f"Total KV Cache Size: {cache.total_cached_tokens()}"
        )
