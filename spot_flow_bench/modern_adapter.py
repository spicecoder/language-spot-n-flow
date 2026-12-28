"""
spot_flow_bench/modern_adapter.py
---------------------------------
Model-agnostic Spot [Grab], Flow & Pulse-Bounded Attention (M_pulse) post-training
adapter for modern open-weight RoPE + GQA LLMs (Qwen2.5, Llama-3, Mistral).

Key Design ("Spot-n-Flow Adapter Service" architecture):
  1. Base open-weight model stays 100% FROZEN (preserving pretrained world knowledge).
  2. Injects lightweight LoRA adapters into (q_proj, k_proj, v_proj, o_proj) plus a
     trainable [STOP] token embedding row.
  3. Attaches a Low-Rank Zero-Init Residual `SpotFlowCompressionGate` (bottleneck
     rank e.g. 128) between Self-Attention and SwiGLU MLP in every layer (~1.5-2%
     trainable parameter overhead, exportable as a standalone ~20 MB adapter file).
  4. Enforces `M_pulse(W)` during parallel training (with optional progressive mask
     annealing) and exact physical KV-cache eviction on top of GQA during generation:
       - W = 0 (strict M_pulse): evicts raw tokens immediately on [STOP] (~85% KV savings).
       - W = 1 (trailing 1-pulse window): keeps current + 1 recent pulse uncompressed and
         evicts all older pulses into [STOP] Compressed Grabs (~75% KV savings, higher recall).
  5. Exposes `analyze_trajectory()` so the trained Grab/Flow router can inspect
     multi-sentence text in real time (e.g., Restricted Flow cyber-exfiltration detection).
"""

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [B, T, head_dim] -> unsqueeze head dim -> [B, 1, T, head_dim]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_embed = (q * cos_u) + (rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (rotate_half(k) * sin_u)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    b, num_kv_heads, slen, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(b, num_kv_heads, n_rep, slen, head_dim)
    return expanded.reshape(b, num_kv_heads * n_rep, slen, head_dim)


def build_windowed_pulse_mask(
    pulse_ids: torch.Tensor,
    stop_mask: torch.Tensor,
    keep_recent_pulses: int = 0,
    dtype: torch.dtype = torch.float32,
    evict_penalty: float = float("-inf"),
) -> torch.Tensor:
    """
    Constructs windowed M_pulse [B, 1, T, T]:
      Allowed iff (k <= q) AND:
        - (pulse[q] - pulse[k] <= keep_recent_pulses), OR
        - (pulse[k] < pulse[q] - keep_recent_pulses AND stop_mask[k] is True)
    """
    bsz, seq_len = pulse_ids.shape
    device = pulse_ids.device

    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)
    causal_ok = k_idx <= q_idx

    q_pulse = pulse_ids.unsqueeze(2)
    k_pulse = pulse_ids.unsqueeze(1)
    recent_ok = (q_pulse - k_pulse) <= keep_recent_pulses
    past_stop_ok = (k_pulse < (q_pulse - keep_recent_pulses)) & stop_mask.unsqueeze(1)

    pulse_allowed = (causal_ok & (recent_ok | past_stop_ok)).unsqueeze(1)
    future_blocked = (~causal_ok).unsqueeze(1).expand(bsz, 1, seq_len, seq_len)

    mask = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    if math.isinf(evict_penalty):
        return mask.masked_fill(~pulse_allowed, float("-inf"))

    evicted_past = causal_ok.unsqueeze(1) & (~pulse_allowed)
    mask = mask.masked_fill(evicted_past, float(evict_penalty))
    mask = mask.masked_fill(future_blocked, float("-inf"))
    return mask


def compute_windowed_mask_sparsity(
    pulse_ids: torch.Tensor,
    stop_mask: torch.Tensor,
    keep_recent_pulses: int = 0,
) -> Dict[str, float]:
    bsz, seq_len = pulse_ids.shape
    device = pulse_ids.device
    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)
    causal_ok = (k_idx <= q_idx).expand(bsz, seq_len, seq_len)

    q_pulse = pulse_ids.unsqueeze(2)
    k_pulse = pulse_ids.unsqueeze(1)
    recent_ok = (q_pulse - k_pulse) <= keep_recent_pulses
    past_stop_ok = (k_pulse < (q_pulse - keep_recent_pulses)) & stop_mask.unsqueeze(1)
    pulse_ok = causal_ok & (recent_ok | past_stop_ok)

    c_pairs = float(causal_ok.sum().item())
    p_pairs = float(pulse_ok.sum().item())
    pruned = 100.0 * (1.0 - p_pairs / max(c_pairs, 1.0))
    return {
        "attention_pruned_pct": round(pruned, 2),
        "effective_attention_density_pct": round(100.0 - pruned, 2),
    }


class LoRALinear(nn.Module):
    """Drop-in frozen-base LoRA adapter (zero-init B -> exact identity at step 0)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.rank = rank
        self.scaling = alpha / max(rank, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        device = base_linear.weight.device
        # Keep trainable LoRA weights in float32 so small AdamW steps never underflow in bf16
        self.lora_A = nn.Linear(in_f, rank, bias=False, device=device, dtype=torch.float32)
        self.lora_B = nn.Linear(rank, out_f, bias=False, device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.lora_B(self.lora_A(self.dropout(x.float()))).to(base_out.dtype)
        return base_out + self.scaling * lora_out


class LowRankSpotFlowCompressionGate(nn.Module):
    """
    Parameter-efficient residual Spot [Grab] & Flow compression gate for modern LLMs.
    Uses bottleneck rank `gate_rank` (e.g. 128) so 24-32 layers add only ~1.5% params.
    Zero-init per-channel `gate_alpha` guarantees exact pretrained identity at step 0.
    """

    def __init__(
        self,
        hidden_size: int,
        gate_rank: int = 128,
        gate_init_scale: float = 0.0,
        device=None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.gate_rank = gate_rank
        # Always float32 master weights for stable AdamW updates alongside bf16 frozen base
        self.router = nn.Linear(hidden_size, 1, bias=True, device=device, dtype=torch.float32)
        self.w_grab_down = nn.Linear(hidden_size, gate_rank, bias=False, device=device, dtype=torch.float32)
        self.w_flow_down = nn.Linear(hidden_size, gate_rank, bias=False, device=device, dtype=torch.float32)
        self.norm = nn.LayerNorm(gate_rank, device=device, dtype=torch.float32)
        self.w_up = nn.Linear(gate_rank, hidden_size, bias=False, device=device, dtype=torch.float32)
        self.gate_alpha = nn.Parameter(
            torch.full((hidden_size,), float(gate_init_scale), device=device, dtype=torch.float32)
        )

    def forward(
        self,
        h: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        device = h.device
        h_f32 = h.float()

        router_logits = self.router(h_f32).squeeze(-1)  # [B, T] float32
        r = torch.sigmoid(router_logits)

        q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
        k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)
        same_pulse_causal = (k_idx <= q_idx) & (pulse_ids.unsqueeze(2) == pulse_ids.unsqueeze(1))

        content_mask = same_pulse_causal & (~stop_mask.unsqueeze(1))
        has_content = content_mask.any(dim=-1, keepdim=True)
        pool_mask = torch.where(has_content, content_mask, same_pulse_causal).float()

        grab_raw = pool_mask * r.unsqueeze(1)
        flow_raw = pool_mask * (1.0 - r).unsqueeze(1)
        grab_w = grab_raw / (grab_raw.sum(dim=-1, keepdim=True) + 1e-6)
        flow_w = flow_raw / (flow_raw.sum(dim=-1, keepdim=True) + 1e-6)

        h_grab = torch.bmm(grab_w, h_f32)
        h_flow = torch.bmm(flow_w, h_f32)

        g_proj = self.w_grab_down(h_grab)
        f_proj = torch.tanh(self.w_flow_down(h_flow))
        g_delta = self.w_up(self.norm(g_proj + f_proj * g_proj))
        g_all = (h_f32 + self.gate_alpha * g_delta).to(h.dtype)

        out = torch.where(stop_mask.unsqueeze(-1), g_all, h)
        return out, router_logits

    @torch.no_grad()
    def compress_single_pulse(
        self,
        pulse_content: torch.Tensor,
        stop_state: torch.Tensor,
    ) -> torch.Tensor:
        pc_f32 = pulse_content.float()
        r = torch.sigmoid(self.router(pc_f32))
        grab_w = r / (r.sum(dim=1, keepdim=True) + 1e-6)
        flow_w = (1.0 - r) / ((1.0 - r).sum(dim=1, keepdim=True) + 1e-6)

        h_grab = (grab_w * pc_f32).sum(dim=1, keepdim=True)
        h_flow = (flow_w * pc_f32).sum(dim=1, keepdim=True)

        g_proj = self.w_grab_down(h_grab)
        f_proj = torch.tanh(self.w_flow_down(h_flow))
        g_delta = self.w_up(self.norm(g_proj + f_proj * g_proj))
        return (stop_state.float() + self.gate_alpha * g_delta).to(stop_state.dtype)


@dataclass
class ModernLayerKVCache:
    """
    GQA-native KV cache supporting physical eviction for arbitrary trailing pulse window W:
      - `compressed_k/v`: [B, num_kv_heads, num_evicted_pulses, head_dim]
      - `completed_recent`: list of completed pulses still inside the trailing window W,
        each stored as (k_pulse, v_pulse, k_stop, v_stop)
      - `active_k/v`: [B, num_kv_heads, active_pulse_len, head_dim]
    """
    compressed_k: Optional[torch.Tensor] = None
    compressed_v: Optional[torch.Tensor] = None
    completed_recent: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=list
    )
    active_k: Optional[torch.Tensor] = None
    active_v: Optional[torch.Tensor] = None

    def total_len(self) -> int:
        total = 0 if self.compressed_k is None else int(self.compressed_k.size(2))
        for k_p, _, _, _ in self.completed_recent:
            total += int(k_p.size(2))
        total += 0 if self.active_k is None else int(self.active_k.size(2))
        return total

    def compressed_len(self) -> int:
        return 0 if self.compressed_k is None else int(self.compressed_k.size(2))

    def visible_kv(self) -> Tuple[torch.Tensor, torch.Tensor]:
        ks = []
        vs = []
        if self.compressed_k is not None:
            ks.append(self.compressed_k)
            vs.append(self.compressed_v)
        for k_p, v_p, _, _ in self.completed_recent:
            ks.append(k_p)
            vs.append(v_p)
        if self.active_k is not None:
            ks.append(self.active_k)
            vs.append(self.active_v)
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)


class ModernSpotFlowWrapper(nn.Module):
    """
    Wraps any HuggingFace RoPE+GQA causal LM (Qwen2.5 / Llama-3 / Mistral) to run:
      - `causal`:    Frozen base + LoRA (standard causal attention)
      - `m_pulse`:   Frozen base + LoRA + M_pulse(W) + physical KV eviction
      - `spot_flow`: Frozen base + LoRA + M_pulse(W) + LowRankSpotFlowCompressionGate
    """

    def __init__(
        self,
        hf_model: nn.Module,
        stop_token_id: int,
        attention_mode: str = "spot_flow",
        keep_recent_pulses: int = 0,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        gate_rank: int = 128,
        gate_init_scale: float = 0.0,
        role_loss_weight: float = 0.5,
        role_pos_weight: float = 0.35,
    ):
        super().__init__()
        self.hf_model = hf_model
        self.base = hf_model.model
        self.lm_head = hf_model.lm_head
        self.config = hf_model.config
        self.stop_token_id = stop_token_id
        self.attention_mode = attention_mode
        self.keep_recent_pulses = keep_recent_pulses
        self.role_loss_weight = role_loss_weight
        self.role_pos_weight = role_pos_weight
        self.lora_rank = lora_rank
        self.gate_rank = gate_rank

        self.num_layers = int(self.config.num_hidden_layers)
        self.hidden_size = int(self.config.hidden_size)
        self.num_heads = int(self.config.num_attention_heads)
        self.num_kv_heads = int(getattr(self.config, "num_key_value_heads", self.num_heads))
        self.head_dim = int(getattr(self.config, "head_dim", self.hidden_size // self.num_heads))
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5

        # Freeze 100% of base pretrained parameters first
        for p in self.hf_model.parameters():
            p.requires_grad = False

        # Dedicated trainable [STOP] input + output head deltas in float32 (keeps base weights 100% frozen!)
        embed_device = self.base.embed_tokens.weight.device
        self.stop_embed_delta = nn.Parameter(
            torch.zeros(self.hidden_size, device=embed_device, dtype=torch.float32)
        )
        self.stop_lm_head_delta = nn.Parameter(
            torch.zeros(self.hidden_size, device=embed_device, dtype=torch.float32)
        )
        self.stop_logit_bias = nn.Parameter(
            torch.zeros(1, device=embed_device, dtype=torch.float32)
        )

        # Inject LoRA adapters on (q_proj, k_proj, v_proj, o_proj) in every layer
        for layer in self.base.layers:
            attn = layer.self_attn
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                orig = getattr(attn, proj_name)
                setattr(attn, proj_name, LoRALinear(orig, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout))

        # Attach Low-Rank Residual SpotFlowCompressionGate to every layer for `spot_flow` arm
        if attention_mode == "spot_flow":
            self.compression_gates = nn.ModuleList([
                LowRankSpotFlowCompressionGate(
                    hidden_size=self.hidden_size,
                    gate_rank=gate_rank,
                    gate_init_scale=gate_init_scale,
                    device=embed_device,
                )
                for _ in range(self.num_layers)
            ])
        else:
            self.compression_gates = None

    def train(self, mode: bool = True):
        """
        Keep the 100% frozen HuggingFace base model out of `hf_model.train(True)`
        so transformers 5.x does not attempt to auto-load Linux-only `triton` /
        `liger-kernels` on Windows, while properly toggling training mode on all
        Spot-n-Flow adapter modules (LoRA dropout + CompressionGates).
        """
        self.training = mode
        for layer in self.base.layers:
            attn = layer.self_attn
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(attn, proj_name, None)
                if isinstance(proj, LoRALinear):
                    proj.training = mode
                    if hasattr(proj.dropout, "train"):
                        proj.dropout.train(mode)
        if self.compression_gates is not None:
            self.compression_gates.train(mode)
        return self

    def param_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "trainable_pct": round(100.0 * trainable / max(total, 1), 2),
        }

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.base.embed_tokens(input_ids)
        is_stop = (input_ids == self.stop_token_id).unsqueeze(-1)
        if is_stop.any():
            x = x + is_stop.to(x.dtype) * self.stop_embed_delta.to(x.dtype).view(1, 1, -1)
        return x

    def _project_logits(self, x_norm: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(x_norm)
        # Apply trainable output projection delta specifically for the newly added [STOP] token
        stop_delta = torch.matmul(x_norm.float(), self.stop_lm_head_delta) + self.stop_logit_bias
        logits = logits.clone()
        logits[..., self.stop_token_id] = logits[..., self.stop_token_id] + stop_delta.to(logits.dtype)
        return logits

    def _compute_rope(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Compatible with transformers 4.44+ and 5.x Qwen2/Llama/Mistral rotary_emb
        return self.base.rotary_emb(x, position_ids)

    def _layer_attn_forward(
        self,
        layer: nn.Module,
        h_norm: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        use_base_only: bool = False,
    ) -> torch.Tensor:
        B, T, _ = h_norm.shape
        attn = layer.self_attn

        q_fn = attn.q_proj.base if (use_base_only and isinstance(attn.q_proj, LoRALinear)) else attn.q_proj
        k_fn = attn.k_proj.base if (use_base_only and isinstance(attn.k_proj, LoRALinear)) else attn.k_proj
        v_fn = attn.v_proj.base if (use_base_only and isinstance(attn.v_proj, LoRALinear)) else attn.v_proj
        o_fn = attn.o_proj.base if (use_base_only and isinstance(attn.o_proj, LoRALinear)) else attn.o_proj

        q = q_fn(h_norm).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k_fn(h_norm).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v_fn(h_norm).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)
        k_rep = repeat_kv(k, self.num_kv_groups)
        v_rep = repeat_kv(v, self.num_kv_groups)

        # Scaled dot-product attention with explicit float32 softmax for numerical stability
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scaling
        scores = scores + attn_mask.to(scores.dtype)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(weights, v_rep)
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return o_fn(out)

    @torch.no_grad()
    def teacher_forward_causal(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Zero-VRAM frozen-base causal teacher forward pass (bypasses LoRA, [STOP]
        deltas, and CompressionGates) for KL self-distillation during Instruct
        Spot-n-Flow compilation.
        """
        B, T = idx.shape
        device = idx.device
        x = self.base.embed_tokens(idx)
        position_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
        cos, sin = self._compute_rope(x, position_ids)

        q_i = torch.arange(T, device=device).view(1, T, 1)
        k_i = torch.arange(T, device=device).view(1, 1, T)
        attn_mask = torch.zeros((1, 1, T, T), device=device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(~(k_i <= q_i).unsqueeze(1), float("-inf"))

        for layer in self.base.layers:
            residual = x
            h_norm = layer.input_layernorm(x)
            h = residual + self._layer_attn_forward(layer, h_norm, cos, sin, attn_mask, use_base_only=True)
            x = h + layer.mlp(layer.post_attention_layernorm(h))

        x = self.base.norm(x)
        return self.lm_head(x)

    def forward(
        self,
        idx: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        role_labels: Optional[torch.Tensor] = None,
        role_valid: Optional[torch.Tensor] = None,
        evict_penalty: float = float("-inf"),
        teacher_logits: Optional[torch.Tensor] = None,
        kl_weight: float = 0.0,
        kl_temp: float = 1.5,
        content_ce_weight: float = 1.0,
        stop_ce_weight: float = 1.0,
    ) -> Dict[str, Optional[torch.Tensor]]:
        B, T = idx.shape
        device = idx.device

        x = self._embed_tokens(idx)
        position_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
        cos, sin = self._compute_rope(x, position_ids)

        if self.attention_mode == "causal":
            q_i = torch.arange(T, device=device).view(1, T, 1)
            k_i = torch.arange(T, device=device).view(1, 1, T)
            attn_mask = torch.zeros((1, 1, T, T), device=device, dtype=x.dtype)
            attn_mask = attn_mask.masked_fill(~(k_i <= q_i).unsqueeze(1), float("-inf"))
        else:
            attn_mask = build_windowed_pulse_mask(
                pulse_ids,
                stop_mask,
                keep_recent_pulses=self.keep_recent_pulses,
                dtype=x.dtype,
                evict_penalty=evict_penalty,
            )

        router_logits_all = []
        for l_idx, layer in enumerate(self.base.layers):
            residual = x
            h_norm = layer.input_layernorm(x)
            attn_out = self._layer_attn_forward(layer, h_norm, cos, sin, attn_mask)
            h = residual + attn_out

            if self.compression_gates is not None:
                h, r_logits = self.compression_gates[l_idx](h, pulse_ids, stop_mask)
                router_logits_all.append(r_logits)

            residual = h
            h_post = layer.post_attention_layernorm(h)
            x = residual + layer.mlp(h_post)

        x = self.base.norm(x)
        logits = self._project_logits(x)

        mean_router_logits = (
            torch.stack(router_logits_all, dim=0).mean(dim=0) if router_logits_all else None
        )

        loss = None
        lm_loss = None
        content_lm_loss = None
        role_loss = None
        kl_loss = None

        if targets is not None:
            logits_f32 = logits.float()
            has_any_target = (targets != -1).any()
            if has_any_target:
                lm_loss = F.cross_entropy(
                    logits_f32.view(-1, logits_f32.size(-1)),
                    targets.view(-1),
                    ignore_index=-1,
                )
            else:
                lm_loss = logits_f32.sum() * 0.0

            content_targets = targets.masked_fill(targets == self.stop_token_id, -1)
            if (content_targets != -1).any():
                content_lm_loss = F.cross_entropy(
                    logits_f32.view(-1, logits_f32.size(-1)),
                    content_targets.view(-1),
                    ignore_index=-1,
                )
            else:
                content_lm_loss = lm_loss

            # Exact token-proportion weighting (never inflate rare [STOP] mean by 25x!)
            n_valid = max(int((targets != -1).sum().item()), 1)
            if content_ce_weight == 1.0 and stop_ce_weight == 1.0:
                loss = lm_loss
            else:
                stop_targets = targets.masked_fill(targets != self.stop_token_id, -1)
                c_sum = (
                    F.cross_entropy(
                        logits_f32.view(-1, logits_f32.size(-1)),
                        content_targets.view(-1),
                        ignore_index=-1,
                        reduction="sum",
                    )
                    if (content_targets != -1).any() and content_ce_weight > 0.0
                    else logits_f32.sum() * 0.0
                )
                s_sum = (
                    F.cross_entropy(
                        logits_f32.view(-1, logits_f32.size(-1)),
                        stop_targets.view(-1),
                        ignore_index=-1,
                        reduction="sum",
                    )
                    if (stop_targets != -1).any() and stop_ce_weight > 0.0
                    else logits_f32.sum() * 0.0
                )
                loss = (content_ce_weight * c_sum + stop_ce_weight * s_sum) / n_valid

            if (
                teacher_logits is not None
                and kl_weight > 0.0
                and (content_targets != -1).any()
            ):
                # Full-vocab KL(p_frozen_causal_with_0_stop || p_spotflow_full):
                # Placing exact 0.0 teacher mass on stop_token_id inside the full softmax
                # (normalized over n_valid, matching stop_ce_weight) gives exact downward
                # gradient on stop_logit_bias at every non-STOP word with zero NaN.
                valid_pos = content_targets != -1
                s_sel = logits_f32[valid_pos]
                t_sel = teacher_logits.float()[valid_pos]
                vocab_n = s_sel.size(-1)

                t_prob_full = torch.zeros_like(s_sel)
                if self.stop_token_id == vocab_n - 1:
                    t_prob_full[:, :-1] = F.softmax(t_sel[:, :-1] / kl_temp, dim=-1)
                else:
                    keep = torch.arange(vocab_n, device=device) != self.stop_token_id
                    t_prob_full[:, keep] = F.softmax(t_sel[:, keep] / kl_temp, dim=-1)

                s_logp_full = F.log_softmax(s_sel / kl_temp, dim=-1)
                kl_loss = (F.kl_div(s_logp_full, t_prob_full, reduction="sum") / n_valid) * (kl_temp * kl_temp)
                loss = loss + kl_weight * kl_loss

            if (
                mean_router_logits is not None
                and role_labels is not None
                and role_valid is not None
                and role_valid.any()
            ):
                pos_w = torch.tensor(self.role_pos_weight, device=device, dtype=torch.float32)
                role_loss = F.binary_cross_entropy_with_logits(
                    mean_router_logits[role_valid].float(),
                    role_labels[role_valid].float(),
                    pos_weight=pos_w,
                )
                loss = loss + self.role_loss_weight * role_loss

        return {
            "logits": logits,
            "loss": loss,
            "lm_loss": lm_loss,
            "content_lm_loss": content_lm_loss,
            "role_loss": role_loss,
            "kl_loss": kl_loss,
            "router_logits": mean_router_logits,
        }

    @torch.no_grad()
    def _step_token(
        self,
        tok_id: int,
        pos_idx: int,
        caches: List[ModernLayerKVCache],
        buffers: List[List[torch.Tensor]],
        device: torch.device,
    ) -> torch.Tensor:
        tok_t = torch.tensor([[tok_id]], dtype=torch.long, device=device)
        pos_t = torch.tensor([[pos_idx]], dtype=torch.long, device=device)
        x_s = self._embed_tokens(tok_t)
        cos, sin = self._compute_rope(x_s, pos_t)

        is_stop = tok_id == self.stop_token_id
        evict_on_stop = self.attention_mode in ("m_pulse", "spot_flow")

        for l_idx, layer in enumerate(self.base.layers):
            residual = x_s
            h_norm = layer.input_layernorm(x_s)
            attn = layer.self_attn

            q = attn.q_proj(h_norm).view(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k_new = attn.k_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_new = attn.v_proj(h_norm).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q, k_new = apply_rope(q, k_new, cos, sin)

            cache = caches[l_idx]
            if cache.active_k is None:
                cache.active_k = k_new
                cache.active_v = v_new
            else:
                cache.active_k = torch.cat([cache.active_k, k_new], dim=2)
                cache.active_v = torch.cat([cache.active_v, v_new], dim=2)

            k_vis, v_vis = cache.visible_kv()
            k_rep = repeat_kv(k_vis, self.num_kv_groups)
            v_rep = repeat_kv(v_vis, self.num_kv_groups)

            scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scaling
            weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_out = torch.matmul(weights, v_rep).transpose(1, 2).contiguous().view(1, 1, self.num_heads * self.head_dim)
            h_s = residual + attn.o_proj(attn_out)

            # Physical KV-cache eviction at [STOP] (respecting trailing window W)
            if evict_on_stop and is_stop:
                cache.completed_recent.append((cache.active_k, cache.active_v, k_new, v_new))
                cache.active_k = None
                cache.active_v = None
                while len(cache.completed_recent) > self.keep_recent_pulses:
                    _, _, old_k_stop, old_v_stop = cache.completed_recent.pop(0)
                    if cache.compressed_k is None:
                        cache.compressed_k = old_k_stop
                        cache.compressed_v = old_v_stop
                    else:
                        cache.compressed_k = torch.cat([cache.compressed_k, old_k_stop], dim=2)
                        cache.compressed_v = torch.cat([cache.compressed_v, old_v_stop], dim=2)

            # Apply Low-Rank Residual SpotFlowCompressionGate at [STOP]
            if self.compression_gates is not None:
                if is_stop:
                    pool_src = torch.cat(buffers[l_idx], dim=1) if buffers[l_idx] else h_s
                    h_s = self.compression_gates[l_idx].compress_single_pulse(pool_src, stop_state=h_s)
                    buffers[l_idx] = []
                else:
                    buffers[l_idx].append(h_s)
            elif evict_on_stop and is_stop:
                buffers[l_idx] = []

            residual = h_s
            x_s = residual + layer.mlp(layer.post_attention_layernorm(h_s))

        return x_s

    @torch.no_grad()
    def generate_with_kv_trace(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        seed: int = 42,
        eos_token_ids: Optional[List[int]] = None,
    ) -> Dict:
        self.eval()
        device = next(self.parameters()).device
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        eos_set = set(eos_token_ids) if eos_token_ids else set()

        caches = [ModernLayerKVCache() for _ in range(self.num_layers)]
        buffers: List[List[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        generated = list(prompt_ids)
        kv_trace: List[Dict] = []

        t0 = time.perf_counter()
        x_step = None

        for idx, tok_id in enumerate(prompt_ids):
            x_step = self._step_token(tok_id, idx, caches, buffers, device)
            c0 = caches[0]
            kv_trace.append({
                "step": len(kv_trace),
                "token_id": int(tok_id),
                "is_stop": tok_id == self.stop_token_id,
                "compressed_kv": c0.compressed_len(),
                "total_kv": c0.total_len(),
            })

        stopped_by_eos = False
        for _ in range(max_new_tokens):
            logits = self._project_logits(self.base.norm(x_step))[:, -1, :].float()
            # Prevent degenerate back-to-back [STOP] tokens
            if generated and generated[-1] == self.stop_token_id:
                logits[:, self.stop_token_id] = float("-inf")
            if temperature <= 0:
                next_tok = int(torch.argmax(logits, dim=-1).item())
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

            if next_tok in eos_set:
                stopped_by_eos = True
                break

            generated.append(next_tok)
            x_step = self._step_token(next_tok, len(generated) - 1, caches, buffers, device)
            c0 = caches[0]
            kv_trace.append({
                "step": len(kv_trace),
                "token_id": int(next_tok),
                "is_stop": next_tok == self.stop_token_id,
                "compressed_kv": c0.compressed_len(),
                "total_kv": c0.total_len(),
            })

        elapsed = time.perf_counter() - t0
        actual_new = max(len(generated) - len(prompt_ids), 1)
        totals = [e["total_kv"] for e in kv_trace]
        bytes_per_elem = 2 if self.base.embed_tokens.weight.dtype in (torch.float16, torch.bfloat16) else 4
        # Exact KV cache bytes per token across all layers (GQA-aware: 2 * L * num_kv_heads * head_dim)
        bytes_per_kv_slot = 2 * self.num_layers * self.num_kv_heads * self.head_dim * bytes_per_elem

        return {
            "generated_ids": generated,
            "kv_trace": kv_trace,
            "elapsed_sec": round(elapsed, 4),
            "tok_per_sec": round(actual_new / max(elapsed, 1e-6), 2),
            "peak_kv": max(totals) if totals else 0,
            "mean_kv": round(sum(totals) / max(len(totals), 1), 2),
            "peak_kv_kb": round((max(totals) * bytes_per_kv_slot) / 1024.0, 1) if totals else 0.0,
            "mean_kv_kb": round(((sum(totals) / max(len(totals), 1)) * bytes_per_kv_slot) / 1024.0, 1) if totals else 0.0,
            "stop_resets": sum(1 for e in kv_trace if e["is_stop"]),
            "stopped_by_eos": stopped_by_eos,
        }

    def export_adapter_state(self) -> Dict[str, torch.Tensor]:
        """Returns ONLY the lightweight trainable Spot-n-Flow adapter tensors (~15-20 MB)."""
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if any(
                tag in k
                for tag in (
                    "lora_A",
                    "lora_B",
                    "compression_gates",
                    "stop_embed_delta",
                    "stop_lm_head_delta",
                    "stop_logit_bias",
                )
            )
        }


# ==============================================================================
# SELF-TEST: VERIFY EXACT EQUIVALENCE ON SYNTHETIC GQA + RoPE BACKBONE (W=0 & W=1)
# ==============================================================================

class _MockRotary(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        freqs = torch.einsum("bt,d->btd", position_ids.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _MockGQAAttn(nn.Module):
    def __init__(self, hidden: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        hd = hidden // n_heads
        self.q_proj = nn.Linear(hidden, n_heads * hd, bias=True)
        self.k_proj = nn.Linear(hidden, n_kv_heads * hd, bias=True)
        self.v_proj = nn.Linear(hidden, n_kv_heads * hd, bias=True)
        self.o_proj = nn.Linear(n_heads * hd, hidden, bias=False)


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.gate = nn.Linear(hidden, hidden * 2, bias=False)
        self.up = nn.Linear(hidden, hidden * 2, bias=False)
        self.down = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = _MockGQAAttn(hidden, n_heads, n_kv_heads)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.mlp = _MockSwiGLUMLP(hidden)


class _MockModernLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, n_layers: int = 2, n_heads: int = 4, n_kv_heads: int = 2):
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            dict(
                num_hidden_layers=n_layers,
                hidden_size=hidden,
                num_attention_heads=n_heads,
                num_key_value_heads=n_kv_heads,
                head_dim=hidden // n_heads,
            ),
        )()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.rotary_emb = _MockRotary(hidden // n_heads)
        self.model.layers = nn.ModuleList([_MockDecoderLayer(hidden, n_heads, n_kv_heads) for _ in range(n_layers)])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def verify_modern_equivalence() -> float:
    """Verifies parallel M_pulse(W)+CompressionGate vs physical GQA+RoPE KV eviction for W=0 and W=1."""
    max_diff = 0.0
    seq = [5, 12, 8, 63, 19, 4, 21, 7, 63, 11, 2, 14, 63, 9, 3]
    pulse_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3]], dtype=torch.long)
    stop_mask = torch.tensor([[t == 63 for t in seq]], dtype=torch.bool)
    idx = torch.tensor([seq], dtype=torch.long)

    for w in (0, 1, 2):
        torch.manual_seed(0)
        base_lm = _MockModernLM()
        wrapper = ModernSpotFlowWrapper(
            base_lm,
            stop_token_id=63,
            attention_mode="spot_flow",
            keep_recent_pulses=w,
            lora_rank=4,
            lora_dropout=0.0,
            gate_rank=16,
            gate_init_scale=0.35,
        )
        wrapper.eval()

        with torch.no_grad():
            par_logits = wrapper(idx, pulse_ids, stop_mask)["logits"]
            caches = [ModernLayerKVCache() for _ in range(wrapper.num_layers)]
            buffers: List[List[torch.Tensor]] = [[] for _ in range(wrapper.num_layers)]
            step_logits = []
            for pos_i, tok_id in enumerate(seq):
                x_s = wrapper._step_token(tok_id, pos_i, caches, buffers, idx.device)
                step_logits.append(wrapper._project_logits(wrapper.base.norm(x_s)))
            step_logits_t = torch.cat(step_logits, dim=1)

        diff = float((par_logits - step_logits_t).abs().max().item())
        assert diff < 1e-4, f"Modern GQA+RoPE equivalence mismatch (W={w}): {diff}"
        max_diff = max(max_diff, diff)
    return max_diff


if __name__ == "__main__":
    diff = verify_modern_equivalence()
    print(f"[PASS] Modern RoPE+GQA Parallel M_pulse(W=0,1)+CompressionGate vs KV-Eviction diff: {diff:.2e}")
