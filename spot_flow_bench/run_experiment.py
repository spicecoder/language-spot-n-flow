"""
spot_flow_bench/run_experiment.py
---------------------------------
Repeatable, dataset-agnostic A/B experiment runner comparing:
  - Arm A (`causal`):    Standard GPT-2 triangular causal attention (O(T) KV cache)
  - Arm B (`m_pulse`):   Pulse-Bounded Attention Mask (M_pulse) + KV eviction (ablation)
  - Arm C (`spot_flow`): Full M_pulse + Vectorized SpotFlowCompressionGate + KV eviction

Produces under `spot_flow_bench/results/<dataset>_<timestamp>/`:
  - `summary.json`: Full reproducible config, metrics, KV traces, and generations
  - `report.md`: Publication-ready Markdown report with tables & side-by-side outputs
  - `loss_curves.png`: Training loss & Content-Only Validation Perplexity comparison
  - `kv_cache_trace.png`: Linear O(T) vs Sawtooth Working-Memory KV-Cache Reset plot
  - `attention_mask_comparison.png`: Side-by-side M_causal vs M_pulse heatmap on real data

Examples:
  # 1. Tiny Shakespeare (matched nanoGPT GPT-2 BPE from scratch):
  python3 -m spot_flow_bench.run_experiment --dataset shakespeare --steps 300

  # 2. Any new dataset (.txt):
  python3 -m spot_flow_bench.run_experiment --dataset my_corpus --input-txt path/to/text.txt --steps 300

  # 3. Pretrained HuggingFace GPT-2 (124M) fine-tuning on CUDA GPU (e.g. HP Omen):
  python3 -m spot_flow_bench.run_experiment --dataset shakespeare --init-from gpt2 --device cuda --steps 500
"""

import argparse
import datetime
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/spot_flow_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tiktoken
import torch

from .models import (
    SpotFlowGPT2,
    SpotFlowGPT2Config,
    build_causal_mask,
    build_pulse_bounded_mask,
    compute_pulse_mask_sparsity,
    verify_parallel_vs_kv_equivalence,
)
from .parser import PULSE_VOCAB_SIZE, STOP_TOKEN_ID, prepare_dataset

DEFAULT_SHAKESPEARE_PROMPTS = [
    "First Citizen:\nBefore we proceed any further,",
    "KING RICHARD II:\nWhat must the king do now?",
    "ROMEO:\nBut soft, what light through yonder window",
    "MENENIUS:\nWhy, masters, my good friends, mine honest",
    "JULIET:\nO Romeo, Romeo! wherefore art thou",
]

DEFAULT_RUSSELL_PROMPTS = [
    "Metaphysics, or the attempt to conceive the world as a whole",
    "The law of causality, I believe, is a relic of a bygone age,",
    "Knowledge by acquaintance differs from knowledge by description in that",
]


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_batch(
    split_data: Dict[str, torch.Tensor],
    batch_size: int,
    block_size: int,
    device: torch.device,
    rng: torch.Generator,
) -> Dict[str, torch.Tensor]:
    n = split_data["tokens"].size(0)
    max_start = n - block_size - 1
    if max_start <= 0:
        raise ValueError(f"Split length ({n}) must exceed block_size + 1 ({block_size + 1}).")

    starts = torch.randint(0, max_start, (batch_size,), generator=rng)
    x = torch.stack([split_data["tokens"][i : i + block_size] for i in starts]).to(device)
    y = torch.stack([split_data["tokens"][i + 1 : i + 1 + block_size] for i in starts]).to(device)
    p = torch.stack([split_data["pulse_ids"][i : i + block_size] for i in starts]).to(device)
    s = torch.stack([split_data["stop_mask"][i : i + block_size] for i in starts]).to(device)
    r = torch.stack([split_data["role_labels"][i : i + block_size] for i in starts]).to(device)
    v = torch.stack([split_data["role_valid"][i : i + block_size] for i in starts]).to(device)

    # Normalize pulse IDs per window so each window starts at pulse 0 cleanly
    p = p - p[:, :1]
    return {"x": x, "y": y, "pulse_ids": p, "stop_mask": s, "role_labels": r, "role_valid": v}


def find_cross_pulse_anchor_targets(
    x: torch.Tensor,
    y: torch.Tensor,
    pulse_ids: torch.Tensor,
    role_labels: torch.Tensor,
    role_valid: torch.Tensor,
    min_pulse_gap: int = 2,
) -> torch.Tensor:
    """
    Identifies validation target positions (b, t) where the ground-truth next token
    y[b, t] is a non-trivial GRAB anchor token that previously appeared as a GRAB
    anchor at least `min_pulse_gap` pulses earlier in the same window.

    Under M_pulse / SpotFlow, the raw earlier occurrence has been evicted from
    attention, so predicting y[b, t] directly probes whether [STOP] Compressed
    Grab vectors retain long-range entity/anchor information across pulses.
    """
    bsz, seq_len = x.shape
    probe_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=x.device)

    x_cpu = x.detach().cpu().tolist()
    y_cpu = y.detach().cpu().tolist()
    p_cpu = pulse_ids.detach().cpu().tolist()
    r_cpu = role_labels.detach().cpu().tolist()
    v_cpu = role_valid.detach().cpu().tolist()

    # Ignore ultra-common punctuation / whitespace / newline tokens (low GPT-2 BPE ASCII ids < 256)
    for b in range(bsz):
        seen_grab_first_pulse: Dict[int, int] = {}
        for t in range(seq_len):
            tok_x = x_cpu[b][t]
            pid = p_cpu[b][t]
            if v_cpu[b][t] and r_cpu[b][t] >= 0.5 and tok_x >= 256 and tok_x != STOP_TOKEN_ID:
                if tok_x not in seen_grab_first_pulse:
                    seen_grab_first_pulse[tok_x] = pid

            tok_y = y_cpu[b][t]
            if tok_y >= 256 and tok_y != STOP_TOKEN_ID and tok_y in seen_grab_first_pulse:
                if pid - seen_grab_first_pulse[tok_y] >= min_pulse_gap:
                    probe_mask[b, t] = True

    return probe_mask


@torch.no_grad()
def evaluate_model(
    model: SpotFlowGPT2,
    val_data: Dict[str, torch.Tensor],
    batch_size: int,
    block_size: int,
    eval_batches: int,
    device: torch.device,
) -> Dict[str, Optional[float]]:
    model.eval()
    eval_rng = torch.Generator()
    eval_rng.manual_seed(2026)

    lm_losses = []
    content_losses = []
    anchor_nll_sum = 0.0
    anchor_top10_hits = 0
    anchor_count = 0
    tp = fp = tn = fn = 0

    for _ in range(eval_batches):
        batch = sample_batch(val_data, batch_size, block_size, device, eval_rng)
        out = model(
            batch["x"],
            batch["pulse_ids"],
            batch["stop_mask"],
            targets=batch["y"],
            role_labels=batch["role_labels"],
            role_valid=batch["role_valid"],
        )
        lm_losses.append(float(out["lm_loss"].item()))
        content_losses.append(float(out["content_lm_loss"].item()))

        # Cross-pulse long-range anchor recall probe
        probe_mask = find_cross_pulse_anchor_targets(
            batch["x"],
            batch["y"],
            batch["pulse_ids"],
            batch["role_labels"],
            batch["role_valid"],
            min_pulse_gap=2,
        )
        if probe_mask.any():
            probe_logits = out["logits"][probe_mask]  # [N_probe, V]
            probe_targets = batch["y"][probe_mask]    # [N_probe]
            nll = torch.nn.functional.cross_entropy(probe_logits, probe_targets, reduction="sum")
            anchor_nll_sum += float(nll.item())
            top10 = torch.topk(probe_logits, k=min(10, probe_logits.size(-1)), dim=-1).indices
            anchor_top10_hits += int((top10 == probe_targets.unsqueeze(-1)).any(dim=-1).sum().item())
            anchor_count += int(probe_targets.numel())

        if out["router_logits"] is not None and batch["role_valid"].any():
            preds = torch.sigmoid(out["router_logits"][batch["role_valid"]]) >= 0.5
            golds = batch["role_labels"][batch["role_valid"]] >= 0.5
            tp += int((preds & golds).sum().item())
            fp += int((preds & ~golds).sum().item())
            tn += int((~preds & ~golds).sum().item())
            fn += int((~preds & golds).sum().item())

    mean_lm = float(np.mean(lm_losses))
    mean_content = float(np.mean(content_losses))

    metrics: Dict[str, Optional[float]] = {
        "val_full_loss": round(mean_lm, 4),
        "val_full_ppl": round(math.exp(min(mean_lm, 20.0)), 2),
        "val_content_loss": round(mean_content, 4),
        "val_content_ppl": round(math.exp(min(mean_content, 20.0)), 2),
        "anchor_probe_tokens": anchor_count,
    }

    if anchor_count > 0:
        anchor_loss = anchor_nll_sum / anchor_count
        metrics["anchor_recall_loss"] = round(anchor_loss, 4)
        metrics["anchor_recall_ppl"] = round(math.exp(min(anchor_loss, 20.0)), 2)
        metrics["anchor_top10_pct"] = round(100.0 * anchor_top10_hits / anchor_count, 2)
    else:
        metrics["anchor_recall_loss"] = None
        metrics["anchor_recall_ppl"] = None
        metrics["anchor_top10_pct"] = None

    total_roles = tp + fp + tn + fn
    if total_roles > 0:
        acc = (tp + tn) / total_roles
        tpr = tp / max(tp + fn, 1)  # GRAB recall
        tnr = tn / max(tn + fp, 1)  # FLOW recall
        bal_acc = 0.5 * (tpr + tnr)

        grab_prec = tp / max(tp + fp, 1)
        grab_f1 = 2 * grab_prec * tpr / max(grab_prec + tpr, 1e-8)

        flow_prec = tn / max(tn + fn, 1)
        flow_f1 = 2 * flow_prec * tnr / max(flow_prec + tnr, 1e-8)

        metrics["router_accuracy_pct"] = round(100.0 * acc, 2)
        metrics["router_balanced_acc_pct"] = round(100.0 * bal_acc, 2)
        metrics["router_grab_f1_pct"] = round(100.0 * grab_f1, 2)
        metrics["router_flow_f1_pct"] = round(100.0 * flow_f1, 2)
    else:
        metrics["router_accuracy_pct"] = None
        metrics["router_balanced_acc_pct"] = None
        metrics["router_grab_f1_pct"] = None
        metrics["router_flow_f1_pct"] = None

    return metrics


def decode_with_stop_markers(enc: tiktoken.Encoding, token_ids: List[int]) -> str:
    parts: List[str] = []
    buf: List[int] = []
    for tid in token_ids:
        if tid == STOP_TOKEN_ID:
            if buf:
                parts.append(enc.decode(buf))
                buf = []
            parts.append(" [STOP] ")
        elif 0 <= tid < 50257:
            buf.append(tid)
    if buf:
        parts.append(enc.decode(buf))
    return "".join(parts)


def distinct_n(token_ids: List[int], n: int = 2) -> float:
    content = [t for t in token_ids if t != STOP_TOKEN_ID]
    if len(content) < n:
        return 0.0
    ngrams = {tuple(content[i : i + n]) for i in range(len(content) - n + 1)}
    return round(len(ngrams) / (len(content) - n + 1), 3)


class PureAdamW:
    """
    Exact decoupled AdamW optimizer supporting per-parameter LR multipliers
    (e.g. higher LR on newly initialized SpotFlowCompressionGate weights when
    adapting pretrained GPT-2), without triggering torch._dynamo/onnx imports.
    """

    def __init__(
        self,
        named_params,
        lr: float = 1e-3,
        betas=(0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        gate_lr_mult: float = 1.0,
    ):
        self.params = []
        self.lr_mults = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            self.params.append(p)
            mult = (
                gate_lr_mult
                if any(k in name for k in ("compression_gate", "stop_embed_delta", "stop_lm_head_delta", "stop_logit_bias"))
                else 1.0
            )
            self.lr_mults.append(mult)

        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_num = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.step_num += 1
        bc1 = 1.0 - self.beta1 ** self.step_num
        bc2 = 1.0 - self.beta2 ** self.step_num
        for p, m, v, mult in zip(self.params, self.m, self.v, self.lr_mults):
            if p.grad is None:
                continue
            eff_lr = self.lr * mult
            g = p.grad
            if self.weight_decay != 0.0 and p.ndim >= 2:
                p.mul_(1.0 - eff_lr * self.weight_decay)
            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            step_size = eff_lr / bc1
            denom = (v.sqrt() / math.sqrt(bc2)).add_(self.eps)
            p.addcdiv_(m, denom, value=-step_size)


def get_evict_penalty(step: int, anneal_steps: int) -> float:
    """
    Progressive mask annealing schedule for retrofitting dense-pretrained LLMs:
      - step 0 -> 0.0 (starts identical to causal attention; zero step-0 shock)
      - steps 1..anneal_steps -> smoothly ramps additive penalty down to -14.0
      - step > anneal_steps -> hard -inf (full M_pulse eviction)
    Validation and generation ALWAYS use hard -inf.
    """
    if anneal_steps <= 0 or step >= anneal_steps:
        return float("-inf")
    frac = step / float(anneal_steps)
    # Quadratic ramp gives gentle initial migration, then strong suppression before snap to -inf
    return -14.0 * (frac * frac)


def get_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int) -> float:
    min_lr = base_lr * 0.1
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return min_lr + coeff * (base_lr - min_lr)


def train_and_evaluate_arm(
    arm: str,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    prompts: List[str],
    enc: tiktoken.Encoding,
    auto_pos_weight: float,
) -> Dict:
    print(f"\n{'=' * 72}")
    print(f"[ARM: {arm.upper()}] Initializing ({args.init_from}) on {device}...")
    print(f"{'=' * 72}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    role_pos_weight = args.role_pos_weight if args.role_pos_weight > 0 else auto_pos_weight
    use_residual_gate = args.residual_gate if args.residual_gate is not None else (args.init_from == "gpt2")
    gate_lr_mult = args.gate_lr_mult if args.gate_lr_mult > 0 else (8.0 if args.init_from == "gpt2" else 1.0)
    anneal_steps = args.mask_anneal_steps if args.mask_anneal_steps >= 0 else (
        int(args.steps * 0.30) if (args.init_from == "gpt2" and arm != "causal") else 0
    )

    if args.init_from == "gpt2":
        model = SpotFlowGPT2.from_pretrained_gpt2(
            attention_mode=arm,
            model_name="gpt2",
            dropout=args.dropout,
            role_loss_weight=args.role_loss_weight,
            role_pos_weight=role_pos_weight,
            residual_gate=use_residual_gate,
            gate_init_scale=0.0,
        )
        block_size = min(args.block_size, model.config.block_size)
    else:
        cfg = SpotFlowGPT2Config(
            vocab_size=PULSE_VOCAB_SIZE,
            stop_token_id=STOP_TOKEN_ID,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
            bias=True,
            attention_mode=arm,
            role_loss_weight=args.role_loss_weight,
            role_pos_weight=role_pos_weight,
            residual_gate=use_residual_gate,
            gate_init_scale=0.0,
        )
        model = SpotFlowGPT2(cfg)
        block_size = args.block_size

    model = model.to(device)
    param_count = model.param_count()
    extra_notes = []
    if arm == "spot_flow":
        extra_notes.append(f"residual_gate={use_residual_gate}")
        extra_notes.append(f"gate_lr_mult={gate_lr_mult:g}x")
        extra_notes.append(f"pos_w={role_pos_weight:.3f}")
    if arm != "causal" and anneal_steps > 0:
        extra_notes.append(f"mask_anneal={anneal_steps} steps")
    extra_str = (" | " + " | ".join(extra_notes)) if extra_notes else ""
    print(
        f"  Parameters: {param_count:,} | arch={model.config.n_layer}L/{model.config.n_head}H/{model.config.n_embd}D | "
        f"block_size={block_size} | steps={args.steps} | batch={args.batch_size}{extra_str}"
    )

    optimizer = PureAdamW(
        model.named_parameters(),
        lr=args.lr,
        weight_decay=0.05,
        betas=(0.9, 0.95),
        gate_lr_mult=gate_lr_mult,
    )
    train_rng = torch.Generator()
    train_rng.manual_seed(args.seed)

    warmup_steps = max(10, args.steps // 10)
    history: List[Dict] = []
    t_train_start = time.perf_counter()

    # Step 0 baseline eval
    init_eval = evaluate_model(model, val_data, args.batch_size, block_size, args.eval_batches, device)
    history.append({"step": 0, "train_loss": init_eval["val_full_loss"], **init_eval})
    print(
        f"  Step   0/{args.steps} | val_content_loss={init_eval['val_content_loss']:.4f} "
        f"(PPL {init_eval['val_content_ppl']:.1f})"
    )

    running_loss = 0.0
    running_n = 0

    for step in range(1, args.steps + 1):
        model.train()
        optimizer.lr = get_lr(step - 1, args.steps, args.lr, warmup_steps)

        evict_pen = get_evict_penalty(step - 1, anneal_steps) if arm != "causal" else float("-inf")
        batch = sample_batch(train_data, args.batch_size, block_size, device, train_rng)
        optimizer.zero_grad(set_to_none=True)
        out = model(
            batch["x"],
            batch["pulse_ids"],
            batch["stop_mask"],
            targets=batch["y"],
            role_labels=batch["role_labels"],
            role_valid=batch["role_valid"],
            evict_penalty=evict_pen,
        )
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += float(out["content_lm_loss"].item())
        running_n += 1

        if step % args.eval_interval == 0 or step == args.steps:
            ev = evaluate_model(model, val_data, args.batch_size, block_size, args.eval_batches, device)
            avg_train = round(running_loss / max(running_n, 1), 4)
            running_loss = 0.0
            running_n = 0
            rec = {"step": step, "train_loss": avg_train, **ev}
            history.append(rec)

            router_str = (
                f" | router bal_acc={ev['router_balanced_acc_pct']:.1f}% "
                f"(GRAB_F1={ev['router_grab_f1_pct']:.1f}%, FLOW_F1={ev['router_flow_f1_pct']:.1f}%)"
                if ev["router_balanced_acc_pct"] is not None
                else ""
            )
            anchor_str = (
                f" | anchor_recall_ppl={ev['anchor_recall_ppl']:.1f} (top10={ev['anchor_top10_pct']:.1f}%)"
                if ev["anchor_recall_ppl"] is not None
                else ""
            )
            print(
                f"  Step {step:3d}/{args.steps} | train_content={avg_train:.4f} | "
                f"val_content={ev['val_content_loss']:.4f} (PPL {ev['val_content_ppl']:.1f}){anchor_str}{router_str}"
            )

    train_elapsed = round(time.perf_counter() - t_train_start, 2)
    final_metrics = history[-1]

    # Generation & KV-cache benchmark across standardized prompts
    generations = []
    for p_idx, prompt_text in enumerate(prompts):
        prompt_ids = enc.encode(prompt_text)
        gen_out = model.generate_with_kv_trace(
            prompt_ids=prompt_ids,
            max_new_tokens=args.gen_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed + p_idx,
        )
        new_ids = gen_out["generated_ids"][len(prompt_ids) :]
        decoded = decode_with_stop_markers(enc, gen_out["generated_ids"])
        generations.append({
            "prompt": prompt_text,
            "prompt_tokens": len(prompt_ids),
            "decoded": decoded,
            "peak_kv": gen_out["peak_kv"],
            "mean_kv": gen_out["mean_kv"],
            "final_kv": gen_out["final_kv"],
            "stop_resets": gen_out["stop_resets"],
            "tok_per_sec": gen_out["tok_per_sec"],
            "distinct_2": distinct_n(new_ids, 2),
            "distinct_3": distinct_n(new_ids, 3),
            "kv_trace": gen_out["kv_trace"] if p_idx == 0 else None,
        })

    avg_peak_kv = round(float(np.mean([g["peak_kv"] for g in generations])), 2)
    avg_mean_kv = round(float(np.mean([g["mean_kv"] for g in generations])), 2)
    avg_resets = round(float(np.mean([g["stop_resets"] for g in generations])), 2)
    avg_tps = round(float(np.mean([g["tok_per_sec"] for g in generations])), 2)
    avg_d2 = round(float(np.mean([g["distinct_2"] for g in generations])), 3)
    avg_d3 = round(float(np.mean([g["distinct_3"] for g in generations])), 3)

    print(
        f"  [Gen Summary] peak_kv={avg_peak_kv} | mean_kv={avg_mean_kv} | "
        f"resets={avg_resets} | distinct-2={avg_d2} | speed={avg_tps} tok/s | train={train_elapsed}s"
    )

    return {
        "arm": arm,
        "param_count": param_count,
        "arch": {
            "n_layer": model.config.n_layer,
            "n_head": model.config.n_head,
            "n_embd": model.config.n_embd,
            "block_size": block_size,
            "residual_gate": use_residual_gate,
            "gate_lr_mult": gate_lr_mult,
            "mask_anneal_steps": anneal_steps,
        },
        "train_elapsed_sec": train_elapsed,
        "final": final_metrics,
        "history": history,
        "generation_summary": {
            "avg_peak_kv": avg_peak_kv,
            "avg_mean_kv": avg_mean_kv,
            "avg_stop_resets": avg_resets,
            "avg_tok_per_sec": avg_tps,
            "avg_distinct_2": avg_d2,
            "avg_distinct_3": avg_d3,
        },
        "generations": generations,
    }


def generate_plots(
    out_dir: str,
    arm_results: Dict[str, Dict],
    val_data: Dict[str, torch.Tensor],
    enc: tiktoken.Encoding,
):
    colors = {"causal": "#334155", "m_pulse": "#d97706", "spot_flow": "#2563eb"}
    labels = {
        "causal": "Arm A: Baseline Causal GPT-2",
        "m_pulse": "Arm B: M_pulse Mask Only",
        "spot_flow": "Arm C: M_pulse + SpotFlowCompressionGate",
    }

    # 1. Loss & Perplexity Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for arm, res in arm_results.items():
        steps = [h["step"] for h in res["history"]]
        val_c = [h["val_content_loss"] for h in res["history"]]
        val_ppl = [h["val_content_ppl"] for h in res["history"]]
        axes[0].plot(steps, val_c, marker="o", markersize=4, label=labels.get(arm, arm), color=colors.get(arm))
        axes[1].plot(steps, val_ppl, marker="o", markersize=4, label=labels.get(arm, arm), color=colors.get(arm))

    axes[0].set_title("Validation Content-Only Loss (Lower is Better)")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Cross-Entropy Loss (excl. [STOP])")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Content-Only Perplexity")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Perplexity (exp loss)")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=160)
    plt.close(fig)

    # 2. KV-Cache Occupancy Trace (Prompt 0)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for arm, res in arm_results.items():
        trace = res["generations"][0]["kv_trace"]
        if not trace:
            continue
        xs = [e["step"] for e in trace]
        ys = [e["total_kv"] for e in trace]
        ax.plot(xs, ys, linewidth=2.0, label=labels.get(arm, arm), color=colors.get(arm))
        if arm == "spot_flow":
            stop_xs = [e["step"] for e in trace if e["is_stop"]]
            stop_ys = [e["total_kv"] for e in trace if e["is_stop"]]
            ax.scatter(stop_xs, stop_ys, color="#dc2626", s=28, zorder=5, label="[STOP] KV-Cache Eviction")

    ax.set_title("Autoregressive KV-Cache Size: Linear O(T) vs Pulse-Reset Sawtooth")
    ax.set_xlabel("Token Step (Prompt Prefill + Generation)")
    ax.set_ylabel("Active + Compressed KV Entries Retained")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "kv_cache_trace.png"), dpi=160)
    plt.close(fig)

    # 3. Real Data M_causal vs M_pulse Attention Mask Heatmap
    win = min(64, val_data["tokens"].size(0))
    p_slice = (val_data["pulse_ids"][:win] - val_data["pulse_ids"][0]).unsqueeze(0)
    s_slice = val_data["stop_mask"][:win].unsqueeze(0)

    m_causal = (build_causal_mask(win, torch.device("cpu"), torch.float32)[0, 0] == 0.0).numpy().astype(float)
    m_pulse = (build_pulse_bounded_mask(p_slice, s_slice, torch.float32)[0, 0] == 0.0).numpy().astype(float)
    sparsity = compute_pulse_mask_sparsity(p_slice, s_slice)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].imshow(m_causal, cmap="Blues", aspect="auto", interpolation="nearest")
    axes[0].set_title("Standard Causal Mask (M_causal)\n100% of past tokens attended")
    axes[0].set_xlabel("Key Token Position")
    axes[0].set_ylabel("Query Token Position")

    axes[1].imshow(m_pulse, cmap="Blues", aspect="auto", interpolation="nearest")
    axes[1].set_title(
        f"Pulse-Bounded Mask (M_pulse)\n{sparsity['attention_pruned_pct']}% of causal attention pruned"
    )
    axes[1].set_xlabel("Key Token Position (vertical lines = [STOP] Grab summaries)")
    axes[1].set_ylabel("Query Token Position")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "attention_mask_comparison.png"), dpi=160)
    plt.close(fig)


def write_markdown_report(
    out_dir: str,
    meta: Dict,
    sparsity_stats: Dict,
    arm_results: Dict[str, Dict],
    args: argparse.Namespace,
    equiv_diff: float,
):
    causal_kv = arm_results.get("causal", {}).get("generation_summary", {}).get("avg_mean_kv")

    first_arch = next(iter(arm_results.values())).get("arch", {})
    n_l = first_arch.get("n_layer", args.n_layer)
    n_h = first_arch.get("n_head", args.n_head)
    n_e = first_arch.get("n_embd", args.n_embd)
    bs = first_arch.get("block_size", args.block_size)
    sf_arch = arm_results.get("spot_flow", {}).get("arch", first_arch)
    retrofit_note = (
        f" | **Retrofit Controls:** `residual_gate={sf_arch.get('residual_gate')}`, "
        f"`mask_anneal_steps={sf_arch.get('mask_anneal_steps')}`, `gate_lr_mult={sf_arch.get('gate_lr_mult')}x`"
    )

    lines = [
        f"# Spot [Grab] & Flow vs. Standard Causal GPT-2 — Benchmark Report",
        "",
        f"- **Dataset:** `{meta['dataset']}` (`{meta['num_units']:,}` units, `{meta['total_tokens']:,}` GPT-2 BPE tokens, `{meta['total_pulses']:,}` pulses)",
        f"- **Parser Mode:** `{meta['parser_mode']}` | **Mean Grabs/Pulse:** `{meta['mean_grabs_per_pulse']}` (`{meta['pct_pulses_le_4_grabs']}%` within <= 4 Grabs ceiling) | **Mean Tokens/Pulse:** `{meta['mean_tokens_per_pulse']}`",
        f"- **Model Init:** `{args.init_from}` (`n_layer={n_l}`, `n_head={n_h}`, `n_embd={n_e}`, `block_size={bs}`, `steps={args.steps}`){retrofit_note}",
        f"- **Attention Sparsity (`M_pulse` on Val Split):** **`{sparsity_stats['attention_pruned_pct']}%`** of standard causal attention pairs pruned (`{sparsity_stats['effective_attention_density_pct']}%` active)",
        f"- **Parallel vs. Physical KV-Eviction Equivalence Self-Test:** PASS (`max_abs_diff = {equiv_diff:.2e}`)",
        "",
        "## 1. Quantitative Comparison Across Arms",
        "",
        "| Arm | Params | Val Content PPL | Cross-Pulse Anchor PPL (Top-10%) | Router BalAcc (GRAB/FLOW F1) | Mean KV | Peak KV | KV Savings | Distinct-2 | Gen Speed |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for arm, res in arm_results.items():
        fin = res["final"]
        gs = res["generation_summary"]
        router_cell = (
            f"{fin['router_balanced_acc_pct']:.1f}% ({fin['router_grab_f1_pct']:.1f}/{fin['router_flow_f1_pct']:.1f})"
            if fin.get("router_balanced_acc_pct") is not None
            else "—"
        )
        anchor_cell = (
            f"{fin['anchor_recall_ppl']:.1f} ({fin['anchor_top10_pct']:.1f}%)"
            if fin.get("anchor_recall_ppl") is not None
            else "—"
        )
        if causal_kv and arm != "causal":
            savings = f"{100.0 * (1.0 - gs['avg_mean_kv'] / causal_kv):.1f}%"
        elif arm == "causal":
            savings = "baseline"
        else:
            savings = "—"

        lines.append(
            f"| `{arm}` | {res['param_count']:,} | {fin['val_content_ppl']:.2f} | "
            f"{anchor_cell} | {router_cell} | {gs['avg_mean_kv']:.1f} | "
            f"{gs['avg_peak_kv']:.1f} | {savings} | {gs['avg_distinct_2']:.3f} | {gs['avg_tok_per_sec']:.1f} tok/s |"
        )

    lines.extend([
        "",
        "## 2. Diagnostic Figures",
        "",
        f"![Loss & Perplexity Curves]({os.path.join(out_dir, 'loss_curves.png')})",
        "",
        f"![KV-Cache Reset Trace]({os.path.join(out_dir, 'kv_cache_trace.png')})",
        "",
        f"![Causal vs M_pulse Attention Mask]({os.path.join(out_dir, 'attention_mask_comparison.png')})",
        "",
        "## 3. Side-by-Side Generation Comparison (Identical Prompts & Seeds)",
        "",
    ])

    num_prompts = len(next(iter(arm_results.values()))["generations"])
    for p_idx in range(min(num_prompts, 3)):
        prompt_text = next(iter(arm_results.values()))["generations"][p_idx]["prompt"]
        lines.append(f"### Prompt {p_idx + 1}: `{prompt_text.replace(chr(10), ' / ')}`")
        lines.append("")
        for arm, res in arm_results.items():
            g = res["generations"][p_idx]
            lines.append(
                f"**`{arm}`** *(mean KV={g['mean_kv']}, peak KV={g['peak_kv']}, stops={g['stop_resets']}, distinct-2={g['distinct_2']})*:"
            )
            lines.append("```text")
            lines.append(g["decoded"].strip())
            lines.append("```")
            lines.append("")

    lines.extend([
        "## 4. Extending to Any New Dataset or Pretrained GPT-2 (124M)",
        "",
        "```bash",
        "# Run the exact same A/B protocol on any custom .txt dataset:",
        "python3 -m spot_flow_bench.run_experiment --dataset my_corpus --input-txt /path/to/corpus.txt --steps 300",
        "",
        "# Run with HP Omen Ollama semantic parsing on a gold slice:",
        "python3 -m spot_flow_bench.parser --dataset my_gold --input-txt /path/to/slice.txt --parser ollama --ollama-url http://192.168.20.50:11434 --ollama-model gemma4:latest",
        "",
        "# Fine-tune pretrained HuggingFace GPT-2 (124M) on CUDA GPU (HP Omen):",
        "python3 -m spot_flow_bench.run_experiment --dataset shakespeare --init-from gpt2 --device cuda --steps 500 --batch-size 8 --lr 1e-4",
        "```",
    ])

    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Repeatable Spot [Grab] & Flow vs Causal GPT-2 Benchmark")
    ap.add_argument("--dataset", default="shakespeare")
    ap.add_argument("--input-txt", default=None, help="Path to custom .txt file for new datasets")
    ap.add_argument("--data-root", default="spot_flow_bench/data")
    ap.add_argument("--results-root", default="spot_flow_bench/results")
    ap.add_argument("--parser", choices=["heuristic", "ollama"], default="heuristic")
    ap.add_argument("--reparse", action="store_true")
    ap.add_argument("--arms", nargs="+", default=["causal", "m_pulse", "spot_flow"], choices=["causal", "m_pulse", "spot_flow"])
    ap.add_argument("--init-from", choices=["scratch", "gpt2"], default="scratch")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--eval-interval", type=int, default=40)
    ap.add_argument("--eval-batches", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--role-loss-weight", type=float, default=0.5)
    ap.add_argument("--role-pos-weight", type=float, default=0.0, help="<=0 auto-computes flow/grab balance ratio")
    ap.add_argument("--residual-gate", dest="residual_gate", action="store_true", default=None, help="Force zero-init residual CompressionGate (auto True for --init-from gpt2)")
    ap.add_argument("--no-residual-gate", dest="residual_gate", action="store_false", help="Force direct overwrite CompressionGate")
    ap.add_argument("--mask-anneal-steps", type=int, default=-1, help="Progressive mask annealing steps (-1 auto: 30% of steps for pretrained gpt2, 0 for scratch)")
    ap.add_argument("--gate-lr-mult", type=float, default=0.0, help="LR multiplier for CompressionGate params (<=0 auto: 8x for pretrained gpt2, 1x for scratch)")
    ap.add_argument("--gen-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    equiv_diff = verify_parallel_vs_kv_equivalence()
    print(f"[Self-Test] Parallel M_pulse+CompressionGate vs Physical KV-Eviction PASS (diff={equiv_diff:.2e})")

    data_dir = os.path.join(args.data_root, args.dataset)
    train_pt = os.path.join(data_dir, "train.pt")
    val_pt = os.path.join(data_dir, "val.pt")
    meta_json = os.path.join(data_dir, "meta.json")

    if args.reparse or not (os.path.exists(train_pt) and os.path.exists(val_pt) and os.path.exists(meta_json)):
        meta = prepare_dataset(
            dataset_name=args.dataset,
            input_txt=args.input_txt,
            out_root=args.data_root,
            parser_mode=args.parser,
        )
    else:
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)

    try:
        train_data = torch.load(train_pt, weights_only=True)
        val_data = torch.load(val_pt, weights_only=True)
    except TypeError:
        train_data = torch.load(train_pt)
        val_data = torch.load(val_pt)

    # Auto-compute balanced pos_weight = num_flow / num_grab from training split
    valid_train_roles = train_data["role_labels"][train_data["role_valid"]]
    n_grab = float((valid_train_roles >= 0.5).sum().item())
    n_flow = float((valid_train_roles < 0.5).sum().item())
    auto_pos_weight = n_flow / max(n_grab, 1.0)
    print(f"[Router Balance] Train GRAB={int(n_grab):,} | FLOW={int(n_flow):,} | auto pos_weight={auto_pos_weight:.3f}")

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    enc = tiktoken.get_encoding("gpt2")

    # Compute validation M_pulse attention sparsity over 20 sampled windows
    sp_rng = torch.Generator()
    sp_rng.manual_seed(99)
    sp_batch = sample_batch(val_data, min(20, max(4, args.batch_size)), args.block_size, torch.device("cpu"), sp_rng)
    sparsity_stats = compute_pulse_mask_sparsity(sp_batch["pulse_ids"], sp_batch["stop_mask"])
    print(
        f"[Mask Sparsity] M_pulse prunes {sparsity_stats['attention_pruned_pct']}% of causal attention pairs "
        f"at block_size={args.block_size}"
    )

    # Pick prompts (built-in defaults or first 3 val sentences for any custom dataset)
    if args.dataset == "shakespeare":
        prompts = DEFAULT_SHAKESPEARE_PROMPTS[:3]
    elif args.dataset.startswith("russell"):
        prompts = DEFAULT_RUSSELL_PROMPTS[:3]
    else:
        val_preview = decode_with_stop_markers(enc, val_data["tokens"][:200].tolist()).split("[STOP]")
        prompts = [p.strip()[:60] for p in val_preview if len(p.strip()) >= 15][:3]
        if not prompts:
            prompts = ["The "]

    arm_results: Dict[str, Dict] = {}
    for arm in args.arms:
        arm_results[arm] = train_and_evaluate_arm(
            arm, train_data, val_data, args, device, prompts, enc, auto_pos_weight
        )

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.abspath(os.path.join(args.results_root, f"{args.dataset}_{args.init_from}_{ts}"))
    os.makedirs(out_dir, exist_ok=True)

    generate_plots(out_dir, arm_results, val_data, enc)
    write_markdown_report(out_dir, meta, sparsity_stats, arm_results, args, equiv_diff)

    summary = {
        "timestamp": ts,
        "device": str(device),
        "args": vars(args),
        "dataset_meta": meta,
        "mask_sparsity": sparsity_stats,
        "equivalence_max_diff": equiv_diff,
        "arms": arm_results,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Complete] Experiment report & plots saved to: {out_dir}")
    print(f"  - Report:  {os.path.join(out_dir, 'report.md')}")
    print(f"  - Summary: {os.path.join(out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
