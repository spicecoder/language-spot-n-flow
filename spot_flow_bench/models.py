"""
spot_flow_bench/models.py
-------------------------
Matched GPT-2 Transformer architecture supporting three controlled experimental arms:
  1. `causal`:    Standard GPT-2 lower-triangular causal attention (O(T) KV cache).
  2. `m_pulse`:   Pulse-Bounded Attention Mask (M_pulse) with physical KV eviction at
                  [STOP] boundaries (ablation isolating the mask without CompressionGate).
  3. `spot_flow`: Full M_pulse + vectorized SpotFlowCompressionGate (separates GRAB vs
                  FLOW tokens via learned router r_t, writes Compressed Grab g_k into
                  [STOP_k] for downstream layers, and physically evicts raw tokens of P_k
                  from the KV-cache during autoregressive generation).

Supports both:
  - Matched from-scratch GPT-2 BPE training (fast on CPU/GPU)
  - Initialization from pretrained HuggingFace `gpt2` (124M) via `--init-from gpt2`

Includes a strict mathematical equivalence test confirming that parallel M_pulse
training and step-by-step physical KV-cache eviction produce identical logits (< 1e-4).
"""

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .parser import PULSE_VOCAB_SIZE, STOP_TOKEN_ID


@dataclass
class SpotFlowGPT2Config:
    vocab_size: int = PULSE_VOCAB_SIZE
    stop_token_id: int = STOP_TOKEN_ID
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = True
    attention_mode: str = "causal"  # "causal" | "m_pulse" | "spot_flow"
    role_loss_weight: float = 0.5
    role_pos_weight: float = 0.30   # balances ~76% GRAB vs ~24% FLOW tokens
    residual_gate: bool = False     # True for pretrained retrofit: h + gate_alpha * g_delta (zero-init)
    gate_init_scale: float = 0.0    # initial scale for residual_gate (0.0 = zero-shock identity at step 0)


@dataclass
class LayerKVCache:
    compressed_k: Optional[torch.Tensor] = None  # [B, H, P, D]
    compressed_v: Optional[torch.Tensor] = None  # [B, H, P, D]
    active_k: Optional[torch.Tensor] = None      # [B, H, L_act, D]
    active_v: Optional[torch.Tensor] = None      # [B, H, L_act, D]

    def compressed_len(self) -> int:
        return 0 if self.compressed_k is None else int(self.compressed_k.size(2))

    def active_len(self) -> int:
        return 0 if self.active_k is None else int(self.active_k.size(2))

    def total_len(self) -> int:
        return self.compressed_len() + self.active_len()


def build_causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)
    allowed = (k_idx <= q_idx).unsqueeze(1)  # [1, 1, T, T]
    mask = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)
    return mask.masked_fill(~allowed, float("-inf"))


def build_pulse_bounded_mask(
    pulse_ids: torch.Tensor,
    stop_mask: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    evict_penalty: float = float("-inf"),
) -> torch.Tensor:
    """
    Constructs M_pulse [B, 1, T, T]:
      - 0.0 for (k <= q) AND (pulse[k] == pulse[q] OR (pulse[k] < pulse[q] AND stop_mask[k]))
      - `evict_penalty` (default -inf; finite negative value during progressive mask annealing)
        for causal past-pulse non-[STOP] tokens
      - -inf for future tokens (k > q)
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

    pulse_allowed = (causal_ok & (same_pulse | past_stop_summary)).unsqueeze(1)
    causal_future_blocked = (~causal_ok).unsqueeze(1).expand(bsz, 1, seq_len, seq_len)

    mask = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    if math.isinf(evict_penalty):
        return mask.masked_fill(~pulse_allowed, float("-inf"))

    evicted_past = causal_ok.unsqueeze(1) & (~pulse_allowed)
    mask = mask.masked_fill(evicted_past, float(evict_penalty))
    mask = mask.masked_fill(causal_future_blocked, float("-inf"))
    return mask


def compute_pulse_mask_sparsity(pulse_ids: torch.Tensor, stop_mask: torch.Tensor) -> Dict[str, float]:
    """
    Measures what fraction of standard causal attention pairs (k <= q) are
    pruned (-inf) by M_pulse.
    """
    bsz, seq_len = pulse_ids.shape
    device = pulse_ids.device
    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)
    causal_ok = (k_idx <= q_idx).expand(bsz, seq_len, seq_len)

    q_pulse = pulse_ids.unsqueeze(2)
    k_pulse = pulse_ids.unsqueeze(1)
    same_pulse = q_pulse == k_pulse
    past_stop = (k_pulse < q_pulse) & stop_mask.unsqueeze(1)
    pulse_ok = causal_ok & (same_pulse | past_stop)

    causal_pairs = float(causal_ok.sum().item())
    pulse_pairs = float(pulse_ok.sum().item())
    pruned_pct = 100.0 * (1.0 - pulse_pairs / max(causal_pairs, 1.0))
    return {
        "causal_allowed_pairs": causal_pairs,
        "m_pulse_allowed_pairs": pulse_pairs,
        "attention_pruned_pct": round(pruned_pct, 2),
        "effective_attention_density_pct": round(100.0 - pruned_pct, 2),
    }


class VectorizedSpotFlowCompressionGate(nn.Module):
    """
    Fully vectorized Grab/Flow compression gate (zero Python token loops).
    At every [STOP_k] position, computes:
      r_t    = sigmoid(router(h_t))            (r_t -> 1 for GRAB, 0 for FLOW)
      h_grab = weighted average of pulse tokens using r_t
      h_flow = weighted average of pulse tokens using (1 - r_t)
      g_k    = LayerNorm(W_grab(h_grab) + tanh(W_flow(h_flow)) * h_grab)
    and writes g_k into the [STOP_k] hidden state for downstream layers.
    """

    def __init__(
        self,
        n_embd: int,
        bias: bool = True,
        residual_gate: bool = False,
        gate_init_scale: float = 0.0,
    ):
        super().__init__()
        self.residual_gate = residual_gate
        self.router = nn.Linear(n_embd, 1, bias=bias)
        self.w_grab = nn.Linear(n_embd, n_embd, bias=False)
        self.w_flow = nn.Linear(n_embd, n_embd, bias=False)
        self.norm = nn.LayerNorm(n_embd)
        if residual_gate:
            # Zero-init per-channel residual gate: starts as identity at step 0 for pretrained LLMs
            self.gate_alpha = nn.Parameter(torch.full((n_embd,), float(gate_init_scale)))
        else:
            self.register_parameter("gate_alpha", None)

    def forward(
        self,
        h: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        device = h.device

        router_logits = self.router(h).squeeze(-1)  # [B, T]
        r = torch.sigmoid(router_logits)            # [B, T]

        q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
        k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)
        same_pulse_causal = (k_idx <= q_idx) & (pulse_ids.unsqueeze(2) == pulse_ids.unsqueeze(1))

        # Pool over content tokens in P_k (excluding [STOP_k] itself unless pulse has length 1)
        content_mask = same_pulse_causal & (~stop_mask.unsqueeze(1))
        has_content = content_mask.any(dim=-1, keepdim=True)
        pool_mask = torch.where(has_content, content_mask, same_pulse_causal).to(h.dtype)

        grab_raw = pool_mask * r.unsqueeze(1)
        flow_raw = pool_mask * (1.0 - r).unsqueeze(1)

        grab_w = grab_raw / (grab_raw.sum(dim=-1, keepdim=True) + 1e-6)
        flow_w = flow_raw / (flow_raw.sum(dim=-1, keepdim=True) + 1e-6)

        h_grab = torch.bmm(grab_w, h)
        h_flow = torch.bmm(flow_w, h)

        g_raw = self.norm(self.w_grab(h_grab) + torch.tanh(self.w_flow(h_flow)) * h_grab)
        g_all = (h + self.gate_alpha * g_raw) if self.residual_gate else g_raw
        out = torch.where(stop_mask.unsqueeze(-1), g_all, h)
        return out, router_logits

    @torch.no_grad()
    def compress_single_pulse(
        self,
        pulse_content: torch.Tensor,
        stop_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Step-by-step inference counterpart matching `forward` exactly.
        `pulse_content`: [B, L, C] hidden states of the active pulse.
        `stop_state`:    [B, 1, C] current [STOP] hidden state (used when residual_gate=True).
        Returns `g_k`:   [B, 1, C].
        """
        r = torch.sigmoid(self.router(pulse_content))  # [B, L, 1]
        grab_w = r / (r.sum(dim=1, keepdim=True) + 1e-6)
        flow_w = (1.0 - r) / ((1.0 - r).sum(dim=1, keepdim=True) + 1e-6)

        h_grab = (grab_w * pulse_content).sum(dim=1, keepdim=True)
        h_flow = (flow_w * pulse_content).sum(dim=1, keepdim=True)
        g_raw = self.norm(self.w_grab(h_grab) + torch.tanh(self.w_flow(h_flow)) * h_grab)
        if self.residual_gate and stop_state is not None:
            return stop_state + self.gate_alpha * g_raw
        return g_raw


class UnifiedGPT2Attention(nn.Module):
    def __init__(self, config: SpotFlowGPT2Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.attention_mode = config.attention_mode

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att + attn_mask
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))

    @torch.no_grad()
    def step(
        self,
        x_step: torch.Tensor,
        is_stop: bool,
        cache: LayerKVCache,
        evict_on_stop: bool,
    ) -> Tuple[torch.Tensor, LayerKVCache]:
        B, _, C = x_step.size()
        q, k_new, v_new = self.c_attn(x_step).split(self.n_embd, dim=2)
        q = q.view(B, 1, self.n_head, self.head_dim).transpose(1, 2)
        k_new = k_new.view(B, 1, self.n_head, self.head_dim).transpose(1, 2)
        v_new = v_new.view(B, 1, self.n_head, self.head_dim).transpose(1, 2)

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

        att = (q @ k_vis.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = F.softmax(att, dim=-1)
        y = (att @ v_vis).transpose(1, 2).contiguous().view(B, 1, C)
        y = self.c_proj(y)

        if evict_on_stop and is_stop:
            # Promote only the [STOP] token's KV entry to compressed memory and evict raw tokens of P_k
            if cache.compressed_k is None:
                cache.compressed_k = k_new
                cache.compressed_v = v_new
            else:
                cache.compressed_k = torch.cat([cache.compressed_k, k_new], dim=2)
                cache.compressed_v = torch.cat([cache.compressed_v, v_new], dim=2)
            cache.active_k = None
            cache.active_v = None

        return y, cache


class GPT2MLP(nn.Module):
    def __init__(self, config: SpotFlowGPT2Config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class UnifiedGPT2Block(nn.Module):
    def __init__(self, config: SpotFlowGPT2Config):
        super().__init__()
        self.attention_mode = config.attention_mode
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = UnifiedGPT2Attention(config)
        self.compression_gate = (
            VectorizedSpotFlowCompressionGate(
                config.n_embd,
                bias=config.bias,
                residual_gate=config.residual_gate,
                gate_init_scale=config.gate_init_scale,
            )
            if config.attention_mode == "spot_flow"
            else None
        )
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = GPT2MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = x + self.attn(self.ln_1(x), attn_mask)
        router_logits = None
        if self.compression_gate is not None:
            h, router_logits = self.compression_gate(h, pulse_ids, stop_mask)
        out = h + self.mlp(self.ln_2(h))
        return out, router_logits

    @torch.no_grad()
    def step(
        self,
        x_step: torch.Tensor,
        is_stop: bool,
        cache: LayerKVCache,
        pulse_buffer: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, LayerKVCache, List[torch.Tensor]]:
        evict_on_stop = self.attention_mode in ("m_pulse", "spot_flow")
        attn_out, cache = self.attn.step(self.ln_1(x_step), is_stop, cache, evict_on_stop)
        h_step = x_step + attn_out

        if self.compression_gate is not None:
            if is_stop:
                pool_src = torch.cat(pulse_buffer, dim=1) if pulse_buffer else h_step
                h_step = self.compression_gate.compress_single_pulse(pool_src, stop_state=h_step)
                pulse_buffer = []
            else:
                pulse_buffer.append(h_step)
        elif evict_on_stop and is_stop:
            pulse_buffer = []

        out = h_step + self.mlp(self.ln_2(h_step))
        return out, cache, pulse_buffer


class SpotFlowGPT2(nn.Module):
    def __init__(self, config: SpotFlowGPT2Config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([UnifiedGPT2Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # GPT-2 weight tying

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_pretrained_gpt2(
        cls,
        attention_mode: str = "causal",
        model_name: str = "gpt2",
        dropout: float = 0.1,
        role_loss_weight: float = 0.5,
        role_pos_weight: float = 0.30,
        residual_gate: bool = True,
        gate_init_scale: float = 0.0,
    ) -> "SpotFlowGPT2":
        """
        Initializes a matched SpotFlowGPT2 directly from HuggingFace pretrained GPT-2
        (e.g., `gpt2` 124M), expanding token embeddings by +1 row for `[STOP]` and
        defaulting to zero-init residual SpotFlowCompressionGate to avoid step-0 shock.
        """
        from transformers import GPT2LMHeadModel

        hf_model = GPT2LMHeadModel.from_pretrained(model_name)
        hf_cfg = hf_model.config

        cfg = SpotFlowGPT2Config(
            vocab_size=PULSE_VOCAB_SIZE,
            stop_token_id=STOP_TOKEN_ID,
            block_size=hf_cfg.n_positions,
            n_layer=hf_cfg.n_layer,
            n_head=hf_cfg.n_head,
            n_embd=hf_cfg.n_embd,
            dropout=dropout,
            bias=True,
            attention_mode=attention_mode,
            role_loss_weight=role_loss_weight,
            role_pos_weight=role_pos_weight,
            residual_gate=residual_gate,
            gate_init_scale=gate_init_scale,
        )
        model = cls(cfg)
        sd = model.state_dict()
        hf_sd = hf_model.state_dict()

        with torch.no_grad():
            sd["transformer.wte.weight"][:50257].copy_(hf_sd["transformer.wte.weight"])
            # Initialize [STOP] embedding as mean of sentence-ending punctuation embeddings (., !, ?, \n)
            anchor_ids = torch.tensor([13, 0, 30, 198], dtype=torch.long)
            sd["transformer.wte.weight"][STOP_TOKEN_ID].copy_(
                hf_sd["transformer.wte.weight"][anchor_ids].mean(dim=0)
            )
            sd["transformer.wpe.weight"].copy_(hf_sd["transformer.wpe.weight"])
            sd["transformer.ln_f.weight"].copy_(hf_sd["transformer.ln_f.weight"])
            sd["transformer.ln_f.bias"].copy_(hf_sd["transformer.ln_f.bias"])

            transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
            for k, v in hf_sd.items():
                if k in ("transformer.wte.weight", "transformer.wpe.weight", "transformer.ln_f.weight", "transformer.ln_f.bias", "lm_head.weight"):
                    continue
                if k not in sd:
                    continue
                if any(k.endswith(t) for t in transposed):
                    sd[k].copy_(v.t())
                else:
                    sd[k].copy_(v)

        return model

    def forward(
        self,
        idx: torch.Tensor,
        pulse_ids: torch.Tensor,
        stop_mask: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        role_labels: Optional[torch.Tensor] = None,
        role_valid: Optional[torch.Tensor] = None,
        evict_penalty: float = float("-inf"),
    ) -> Dict[str, Optional[torch.Tensor]]:
        device = idx.device
        _, t = idx.size()
        assert t <= self.config.block_size, f"seq len {t} > block_size {self.config.block_size}"

        pos = torch.arange(0, t, dtype=torch.long, device=device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))

        if self.config.attention_mode == "causal":
            attn_mask = build_causal_mask(t, device=device, dtype=x.dtype)
        else:
            attn_mask = build_pulse_bounded_mask(
                pulse_ids, stop_mask, dtype=x.dtype, evict_penalty=evict_penalty
            )

        router_logits_all = []
        for block in self.transformer.h:
            x, r_logits = block(x, attn_mask, pulse_ids, stop_mask)
            if r_logits is not None:
                router_logits_all.append(r_logits)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        mean_router_logits = (
            torch.stack(router_logits_all, dim=0).mean(dim=0) if router_logits_all else None
        )

        loss = None
        lm_loss = None
        content_lm_loss = None
        role_loss = None

        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
            # Fair apples-to-apples LM loss evaluated ONLY on non-[STOP] content tokens
            content_targets = targets.masked_fill(targets == self.config.stop_token_id, -1)
            if (content_targets != -1).any():
                content_lm_loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    content_targets.view(-1),
                    ignore_index=-1,
                )
            else:
                content_lm_loss = lm_loss

            loss = lm_loss

            if (
                mean_router_logits is not None
                and role_labels is not None
                and role_valid is not None
                and role_valid.any()
            ):
                pos_w = torch.tensor(self.config.role_pos_weight, device=logits.device, dtype=logits.dtype)
                role_loss = F.binary_cross_entropy_with_logits(
                    mean_router_logits[role_valid],
                    role_labels[role_valid],
                    pos_weight=pos_w,
                )
                loss = lm_loss + self.config.role_loss_weight * role_loss

        return {
            "logits": logits,
            "loss": loss,
            "lm_loss": lm_loss,
            "content_lm_loss": content_lm_loss,
            "role_loss": role_loss,
            "router_logits": mean_router_logits,
        }

    @torch.no_grad()
    def generate_with_kv_trace(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        seed: int = 42,
    ) -> Dict:
        """
        Step-by-step autoregressive generation tracking real KV-cache entries
        at every token step (linear O(T) growth for `causal` vs sawtooth
        working-memory reset for `m_pulse` and `spot_flow`).
        """
        self.eval()
        device = next(self.parameters()).device
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        caches = [LayerKVCache() for _ in range(self.config.n_layer)]
        buffers: List[List[torch.Tensor]] = [[] for _ in range(self.config.n_layer)]
        generated = list(prompt_ids)
        kv_trace: List[Dict] = []

        t0 = time.perf_counter()

        def step_token(tok_id: int, pos_idx: int) -> torch.Tensor:
            pos_clamped = pos_idx % self.config.block_size
            tok_t = torch.tensor([[tok_id]], dtype=torch.long, device=device)
            pos_t = torch.tensor([pos_clamped], dtype=torch.long, device=device)
            x_s = self.transformer.wte(tok_t) + self.transformer.wpe(pos_t)
            is_stop = tok_id == self.config.stop_token_id
            for l_idx, block in enumerate(self.transformer.h):
                x_s, caches[l_idx], buffers[l_idx] = block.step(
                    x_s, is_stop, caches[l_idx], buffers[l_idx]
                )
            c0 = caches[0]
            kv_trace.append({
                "step": len(kv_trace),
                "token_id": int(tok_id),
                "is_stop": bool(is_stop),
                "compressed_kv": c0.compressed_len(),
                "active_kv": c0.active_len(),
                "total_kv": c0.total_len(),
            })
            return x_s

        x_step = None
        for idx, tok_id in enumerate(prompt_ids):
            x_step = step_token(tok_id, idx)

        for _ in range(max_new_tokens):
            logits = self.lm_head(self.transformer.ln_f(x_step))[:, -1, :]
            if temperature <= 0:
                next_tok = int(torch.argmax(logits, dim=-1).item())
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

            generated.append(next_tok)
            x_step = step_token(next_tok, len(generated) - 1)

        elapsed = time.perf_counter() - t0
        totals = [e["total_kv"] for e in kv_trace]
        stop_count = sum(1 for e in kv_trace if e["is_stop"])

        return {
            "generated_ids": generated,
            "kv_trace": kv_trace,
            "elapsed_sec": round(elapsed, 4),
            "tok_per_sec": round(max_new_tokens / max(elapsed, 1e-6), 2),
            "peak_kv": max(totals) if totals else 0,
            "mean_kv": round(sum(totals) / max(len(totals), 1), 2),
            "final_kv": totals[-1] if totals else 0,
            "stop_resets": stop_count,
        }


def verify_parallel_vs_kv_equivalence() -> float:
    """
    Rigorous self-test verifying that BOTH standard and residual-gated parallel
    M_pulse + CompressionGate produce identical logits to physical KV-cache eviction.
    """
    max_diff = 0.0
    for residual_gate, gate_init in ((False, 0.0), (True, 0.35)):
        torch.manual_seed(0)
        cfg = SpotFlowGPT2Config(
            vocab_size=64,
            stop_token_id=63,
            block_size=32,
            n_layer=3,
            n_head=4,
            n_embd=32,
            dropout=0.0,
            attention_mode="spot_flow",
            residual_gate=residual_gate,
            gate_init_scale=gate_init,
        )
        model = SpotFlowGPT2(cfg)
        model.eval()

        seq = [5, 12, 8, 63, 19, 4, 21, 7, 63, 11, 2, 14]
        pulse_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2]], dtype=torch.long)
        stop_mask = torch.tensor([[t == 63 for t in seq]], dtype=torch.bool)
        idx = torch.tensor([seq], dtype=torch.long)

        with torch.no_grad():
            par_logits = model(idx, pulse_ids, stop_mask)["logits"]

            caches = [LayerKVCache() for _ in range(cfg.n_layer)]
            buffers: List[List[torch.Tensor]] = [[] for _ in range(cfg.n_layer)]
            step_logits = []
            for pos_i, tok_id in enumerate(seq):
                x_s = model.transformer.wte(torch.tensor([[tok_id]])) + model.transformer.wpe(torch.tensor([pos_i]))
                is_stop = tok_id == cfg.stop_token_id
                for l_i, block in enumerate(model.transformer.h):
                    x_s, caches[l_i], buffers[l_i] = block.step(x_s, is_stop, caches[l_i], buffers[l_i])
                step_logits.append(model.lm_head(model.transformer.ln_f(x_s)))
            step_logits_t = torch.cat(step_logits, dim=1)

        diff = float((par_logits - step_logits_t).abs().max().item())
        assert diff < 1e-4, f"Parallel vs KV-reset mismatch (residual_gate={residual_gate}): {diff}"
        max_diff = max(max_diff, diff)
    return max_diff


if __name__ == "__main__":
    diff = verify_parallel_vs_kv_equivalence()
    print(f"[PASS] Parallel M_pulse+CompressionGate vs physical KV-eviction max abs diff: {diff:.2e}")
