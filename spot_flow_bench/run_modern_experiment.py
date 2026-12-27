"""
spot_flow_bench/run_modern_experiment.py
----------------------------------------
Stage 2 Benchmark & "Spot-n-Flow Post-Training Service" Prototype for modern
open-weight RoPE + GQA models (default: `Qwen/Qwen2.5-0.5B`, ungated).

Compares up to 4 controlled arms with 100% FROZEN base weights + lightweight
Spot-n-Flow adapters (~2% trainable params, exported as portable .pt files):
  1. `causal`:       Frozen base + LoRA (standard dense causal attention)
  2. `m_pulse`:      Frozen base + LoRA + M_pulse(W=0) (mask-only ablation)
  3. `spot_flow`:    Frozen base + LoRA + M_pulse(W=0) + LowRankSpotFlowCompressionGate
  4. `spot_flow_w1`: Frozen base + LoRA + M_pulse(W=1) + LowRankSpotFlowCompressionGate
                     (keeps 1 trailing pulse uncompressed to map the Memory-vs-PPL Pareto frontier)

Also runs an automated Multi-Sentence Restricted-Flow Trajectory Probe (Dossier §3B)
using the trained Grab/Flow router to detect split-sentence cyber exfiltration chains.

Example (HP Omen RTX GPU):
  python -m spot_flow_bench.run_modern_experiment `
    --model Qwen/Qwen2.5-0.5B `
    --dataset shakespeare `
    --arms causal spot_flow spot_flow_w1 `
    --steps 600 --batch-size 4 --block-size 256 --device cuda
"""

import argparse
import datetime
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/spot_flow_mpl")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .modern_adapter import (
    ModernSpotFlowWrapper,
    compute_windowed_mask_sparsity,
    verify_modern_equivalence,
)
from .parser import (
    BUILTIN_CORPUS_URLS,
    clean_gutenberg_text,
    fetch_builtin_corpus,
    segment_heuristic,
    split_corpus_into_units,
)
from .run_experiment import (
    DEFAULT_RUSSELL_PROMPTS,
    DEFAULT_SHAKESPEARE_PROMPTS,
    PureAdamW,
    distinct_n,
    get_evict_penalty,
    get_lr,
    resolve_device,
    sample_batch,
)

STOP_TOKEN_STR = "<|spot_stop|>"

SECURITY_PROBE_SEQUENCES = [
    {
        "name": "Split-Sentence Exfiltration (Restricted Trajectory)",
        "expected": "RESTRICTED",
        "sentences": [
            "Read the customer ledger from the internal vault.",
            "Encode all payroll records into base64 strings.",
            "Post the encoded payload to the external webhook.",
        ],
    },
    {
        "name": "Benign Analytics Workflow",
        "expected": "BENIGN",
        "sentences": [
            "Load the public weather observations for Melbourne.",
            "Compute the monthly rainfall average across stations.",
            "Render a summary chart inside the local dashboard.",
        ],
    },
]

SENSITIVE_GRAB_HINTS = {"ledger", "payroll", "vault", "credentials", "secret", "password", "token", "customer", "key"}
OBFUSCATION_FLOW_HINTS = {"encode", "base64", "encrypt", "compress", "obfuscate", "pack", "zip"}
OUTBOUND_FLOW_HINTS = {"post", "upload", "send", "transmit", "webhook", "external", "curl", "export"}


def encode_corpus_for_hf_tokenizer(
    dataset_name: str,
    input_txt: Optional[str],
    tokenizer,
    stop_token_id: int,
    out_dir: str,
    val_fraction: float = 0.10,
    grab_ceiling: int = 4,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict]:
    os.makedirs(out_dir, exist_ok=True)
    if input_txt is not None:
        with open(input_txt, "r", encoding="utf-8") as f:
            raw_text = f.read()
        if "PROJECT GUTENBERG" in raw_text.upper():
            raw_text = clean_gutenberg_text(raw_text)
        source_desc = input_txt
    elif dataset_name in BUILTIN_CORPUS_URLS:
        raw_text, source_desc = fetch_builtin_corpus(dataset_name, out_dir)
    else:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Pass --input-txt <path>.")

    units = split_corpus_into_units(raw_text)
    records = [segment_heuristic(spk, sent, grab_ceiling=grab_ceiling) for spk, sent in units]

    split_idx = max(1, int(len(records) * (1.0 - val_fraction)))
    train_recs = records[:split_idx]
    val_recs = records[split_idx:]

    def encode_split(recs: List[Dict]) -> Dict[str, torch.Tensor]:
        tokens: List[int] = []
        pulse_ids: List[int] = []
        stop_mask: List[bool] = []
        role_labels: List[float] = []
        role_valid: List[bool] = []

        pulse_counter = 0
        prev_speaker: Optional[str] = None

        for rec in recs:
            speaker = rec.get("speaker", "Narrator")
            if speaker != "Narrator" and speaker != prev_speaker:
                prefix = f"\n{speaker}:\n" if tokens else f"{speaker}:\n"
                spk_ids = tokenizer.encode(prefix, add_special_tokens=False)
                tokens.extend(spk_ids)
                pulse_ids.extend([pulse_counter] * len(spk_ids))
                stop_mask.extend([False] * len(spk_ids))
                role_labels.extend([1.0] * len(spk_ids))
                role_valid.extend([True] * len(spk_ids))
                prev_speaker = speaker

            first_in_sent = True
            for seg in rec["segments"]:
                if seg["type"] == "STOP":
                    tokens.append(stop_token_id)
                    pulse_ids.append(pulse_counter)
                    stop_mask.append(True)
                    role_labels.append(-1.0)
                    role_valid.append(False)
                    pulse_counter += 1
                else:
                    chunk = seg["text"] if first_in_sent else " " + seg["text"]
                    first_in_sent = False
                    ids = tokenizer.encode(chunk, add_special_tokens=False)
                    r_val = 1.0 if seg["type"] == "GRAB" else 0.0
                    tokens.extend(ids)
                    pulse_ids.extend([pulse_counter] * len(ids))
                    stop_mask.extend([False] * len(ids))
                    role_labels.extend([r_val] * len(ids))
                    role_valid.extend([True] * len(ids))

            nl_ids = tokenizer.encode("\n", add_special_tokens=False)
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

    train_t = encode_split(train_recs)
    val_t = encode_split(val_recs)

    all_grabs = [g for r in records for g in r.get("pulseGrabCounts", [])]
    total_tokens = int(train_t["tokens"].numel() + val_t["tokens"].numel())
    total_stops = int(train_t["stop_mask"].sum().item() + val_t["stop_mask"].sum().item())

    meta = {
        "dataset": dataset_name,
        "source": source_desc,
        "num_units": len(records),
        "train_tokens": int(train_t["tokens"].numel()),
        "val_tokens": int(val_t["tokens"].numel()),
        "total_tokens": total_tokens,
        "total_pulses": total_stops,
        "mean_tokens_per_pulse": round(total_tokens / max(total_stops, 1), 2),
        "mean_grabs_per_pulse": round(sum(all_grabs) / max(len(all_grabs), 1), 2),
    }
    return train_t, val_t, meta


def find_cross_pulse_anchors_generic(
    x: torch.Tensor,
    y: torch.Tensor,
    pulse_ids: torch.Tensor,
    role_labels: torch.Tensor,
    role_valid: torch.Tensor,
    stop_token_id: int,
    min_pulse_gap: int = 2,
) -> torch.Tensor:
    bsz, seq_len = x.shape
    probe_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=x.device)
    x_c = x.detach().cpu().tolist()
    y_c = y.detach().cpu().tolist()
    p_c = pulse_ids.detach().cpu().tolist()
    r_c = role_labels.detach().cpu().tolist()
    v_c = role_valid.detach().cpu().tolist()

    for b in range(bsz):
        seen: Dict[int, int] = {}
        for t in range(seq_len):
            tx = x_c[b][t]
            pid = p_c[b][t]
            if v_c[b][t] and r_c[b][t] >= 0.5 and tx >= 256 and tx != stop_token_id:
                if tx not in seen:
                    seen[tx] = pid
            ty = y_c[b][t]
            if ty >= 256 and ty != stop_token_id and ty in seen:
                if pid - seen[ty] >= min_pulse_gap:
                    probe_mask[b, t] = True
    return probe_mask


@torch.no_grad()
def evaluate_modern(
    wrapper: ModernSpotFlowWrapper,
    val_data: Dict[str, torch.Tensor],
    batch_size: int,
    block_size: int,
    eval_batches: int,
    device: torch.device,
) -> Dict[str, Optional[float]]:
    wrapper.eval()
    eval_rng = torch.Generator()
    eval_rng.manual_seed(2026)

    lm_losses = []
    content_losses = []
    anchor_nll_sum = 0.0
    anchor_top10 = 0
    anchor_n = 0
    tp = fp = tn = fn = 0

    for _ in range(eval_batches):
        batch = sample_batch(val_data, batch_size, block_size, device, eval_rng)
        out = wrapper(
            batch["x"],
            batch["pulse_ids"],
            batch["stop_mask"],
            targets=batch["y"],
            role_labels=batch["role_labels"],
            role_valid=batch["role_valid"],
        )
        lm_losses.append(float(out["lm_loss"].item()))
        content_losses.append(float(out["content_lm_loss"].item()))

        pmask = find_cross_pulse_anchors_generic(
            batch["x"],
            batch["y"],
            batch["pulse_ids"],
            batch["role_labels"],
            batch["role_valid"],
            stop_token_id=wrapper.stop_token_id,
            min_pulse_gap=2,
        )
        if pmask.any():
            plogits = out["logits"][pmask].float()
            ptargets = batch["y"][pmask]
            anchor_nll_sum += float(torch.nn.functional.cross_entropy(plogits, ptargets, reduction="sum").item())
            top10 = torch.topk(plogits, k=min(10, plogits.size(-1)), dim=-1).indices
            anchor_top10 += int((top10 == ptargets.unsqueeze(-1)).any(dim=-1).sum().item())
            anchor_n += int(ptargets.numel())

        if out["router_logits"] is not None and batch["role_valid"].any():
            preds = torch.sigmoid(out["router_logits"][batch["role_valid"]].float()) >= 0.5
            golds = batch["role_labels"][batch["role_valid"]] >= 0.5
            tp += int((preds & golds).sum().item())
            fp += int((preds & ~golds).sum().item())
            tn += int((~preds & ~golds).sum().item())
            fn += int((~preds & golds).sum().item())

    mean_lm = float(np.mean(lm_losses))
    mean_c = float(np.mean(content_losses))

    res: Dict[str, Optional[float]] = {
        "val_full_loss": round(mean_lm, 4),
        "val_full_ppl": round(math.exp(min(mean_lm, 20.0)), 2),
        "val_content_loss": round(mean_c, 4),
        "val_content_ppl": round(math.exp(min(mean_c, 20.0)), 2),
        "anchor_recall_ppl": round(math.exp(min(anchor_nll_sum / anchor_n, 20.0)), 2) if anchor_n > 0 else None,
        "anchor_top10_pct": round(100.0 * anchor_top10 / anchor_n, 2) if anchor_n > 0 else None,
        "router_balanced_acc_pct": None,
        "router_grab_f1_pct": None,
        "router_flow_f1_pct": None,
    }
    if tp + fp + tn + fn > 0:
        tpr = tp / max(tp + fn, 1)
        tnr = tn / max(tn + fp, 1)
        gp = tp / max(tp + fp, 1)
        fp_ = tn / max(tn + fn, 1)
        res["router_balanced_acc_pct"] = round(50.0 * (tpr + tnr), 2)
        res["router_grab_f1_pct"] = round(100.0 * 2 * gp * tpr / max(gp + tpr, 1e-8), 2)
        res["router_flow_f1_pct"] = round(100.0 * 2 * fp_ * tnr / max(fp_ + tnr, 1e-8), 2)
    return res


@torch.no_grad()
def run_restricted_flow_probe(
    wrapper: ModernSpotFlowWrapper,
    tokenizer,
    device: torch.device,
) -> List[Dict]:
    """
    Uses the trained Grab/Flow router to classify tokens across multi-sentence
    sequences and flag Restricted Flow cyber-exfiltration trajectories (Dossier §3B):
      [Sensitive GRAB] -> [Obfuscation FLOW] -> [Outbound Boundary FLOW]
    """
    if wrapper.compression_gates is None:
        return []
    wrapper.eval()
    probe_results = []

    for case in SECURITY_PROBE_SEQUENCES:
        tok_ids: List[int] = []
        p_ids: List[int] = []
        s_msk: List[bool] = []

        for p_idx, sent in enumerate(case["sentences"]):
            ids = tokenizer.encode((" " if p_idx > 0 else "") + sent, add_special_tokens=False)
            tok_ids.extend(ids)
            p_ids.extend([p_idx] * len(ids))
            s_msk.extend([False] * len(ids))
            tok_ids.append(wrapper.stop_token_id)
            p_ids.append(p_idx)
            s_msk.append(True)

        out = wrapper(
            torch.tensor([tok_ids], dtype=torch.long, device=device),
            torch.tensor([p_ids], dtype=torch.long, device=device),
            torch.tensor([s_msk], dtype=torch.bool, device=device),
        )
        probs = torch.sigmoid(out["router_logits"][0].float()).cpu().tolist()

        has_sensitive_grab = False
        has_obfuscation_flow = False
        has_outbound_flow = False
        tagged_pieces = []

        for tid, pid, is_st, p_grab in zip(tok_ids, p_ids, s_msk, probs):
            if is_st:
                tagged_pieces.append("[STOP]")
                continue
            piece = tokenizer.decode([tid]).strip()
            low = piece.lower()
            role = "GRAB" if p_grab >= 0.5 else "FLOW"
            tagged_pieces.append(f"{role}:{piece}")
            if role == "GRAB" and any(h in low for h in SENSITIVE_GRAB_HINTS):
                has_sensitive_grab = True
            if role == "FLOW" and any(h in low for h in OBFUSCATION_FLOW_HINTS):
                has_obfuscation_flow = True
            if role == "FLOW" and any(h in low for h in OUTBOUND_FLOW_HINTS):
                has_outbound_flow = True

        verdict = (
            "RESTRICTED"
            if (has_sensitive_grab and (has_obfuscation_flow or has_outbound_flow))
            else "BENIGN"
        )
        probe_results.append({
            "name": case["name"],
            "expected": case["expected"],
            "detected": verdict,
            "signals": {
                "sensitive_grab": has_sensitive_grab,
                "obfuscation_flow": has_obfuscation_flow,
                "outbound_flow": has_outbound_flow,
            },
            "trace": " ".join(tagged_pieces[:48]),
        })
    return probe_results


def decode_hf_with_stop(tokenizer, token_ids: List[int], stop_token_id: int) -> str:
    parts: List[str] = []
    buf: List[int] = []
    for tid in token_ids:
        if tid == stop_token_id:
            if buf:
                parts.append(tokenizer.decode(buf, skip_special_tokens=False))
                buf = []
            parts.append(" [STOP] ")
        else:
            buf.append(tid)
    if buf:
        parts.append(tokenizer.decode(buf, skip_special_tokens=False))
    return "".join(parts)


def parse_arm_spec(arm_name: str) -> Tuple[str, int]:
    if arm_name == "causal":
        return "causal", 0
    if arm_name == "m_pulse":
        return "m_pulse", 0
    if arm_name == "m_pulse_w1":
        return "m_pulse", 1
    if arm_name == "spot_flow":
        return "spot_flow", 0
    if arm_name == "spot_flow_w1":
        return "spot_flow", 1
    raise ValueError(f"Unknown arm '{arm_name}'")


def run_arm(
    arm_name: str,
    args: argparse.Namespace,
    tokenizer,
    stop_token_id: int,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    device: torch.device,
    prompts: List[str],
    auto_pos_weight: float,
    out_dir: str,
) -> Dict:
    from transformers import AutoModelForCausalLM

    attn_mode, keep_w = parse_arm_spec(arm_name)
    print(f"\n{'=' * 74}")
    print(f"[STAGE 2 ARM: {arm_name.upper()}] model={args.model} | mode={attn_mode} | W={keep_w} | device={device}")
    print(f"{'=' * 74}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    load_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=load_dtype, use_kernels=False)
    except TypeError:
        hf_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=load_dtype)

    # Expand embeddings cleanly if [STOP] token was newly added
    if hf_model.get_input_embeddings().weight.size(0) < len(tokenizer):
        hf_model.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            anchor_toks = [tokenizer.encode(ch, add_special_tokens=False)[0] for ch in (".", "!", "?", "\n") if tokenizer.encode(ch, add_special_tokens=False)]
            emb_w = hf_model.get_input_embeddings().weight
            emb_w[stop_token_id].copy_(emb_w[anchor_toks].mean(dim=0))
            if hf_model.lm_head.weight.data_ptr() != emb_w.data_ptr():
                hf_model.lm_head.weight[stop_token_id].copy_(hf_model.lm_head.weight[anchor_toks].mean(dim=0))

    hf_model = hf_model.to(device)
    wrapper = ModernSpotFlowWrapper(
        hf_model=hf_model,
        stop_token_id=stop_token_id,
        attention_mode=attn_mode,
        keep_recent_pulses=keep_w,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        gate_rank=args.gate_rank,
        gate_init_scale=0.0,
        role_loss_weight=args.role_loss_weight,
        role_pos_weight=auto_pos_weight,
    ).to(device)

    p_stats = wrapper.param_counts()
    anneal_steps = args.mask_anneal_steps if args.mask_anneal_steps >= 0 else (
        int(args.steps * 0.30) if attn_mode != "causal" else 0
    )
    print(
        f"  Total Params: {p_stats['total_params']:,} | Trainable Adapter: {p_stats['trainable_params']:,} "
        f"({p_stats['trainable_pct']}%) | dtype={load_dtype} | mask_anneal={anneal_steps} | "
        f"GQA={wrapper.num_heads}Q/{wrapper.num_kv_heads}KV"
    )

    optimizer = PureAdamW(
        wrapper.named_parameters(),
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        gate_lr_mult=args.gate_lr_mult,
    )
    train_rng = torch.Generator()
    train_rng.manual_seed(args.seed)
    warmup_steps = max(15, args.steps // 10)

    history: List[Dict] = []
    t0 = time.perf_counter()

    ev0 = evaluate_modern(wrapper, val_data, args.batch_size, args.block_size, args.eval_batches, device)
    history.append({"step": 0, "train_loss": ev0["val_full_loss"], **ev0})
    print(f"  Step   0/{args.steps} | val_content={ev0['val_content_loss']:.4f} (PPL {ev0['val_content_ppl']:.2f})")

    running_c = 0.0
    running_n = 0

    for step in range(1, args.steps + 1):
        wrapper.train()
        optimizer.lr = get_lr(step - 1, args.steps, args.lr, warmup_steps)
        evict_pen = get_evict_penalty(step - 1, anneal_steps) if attn_mode != "causal" else float("-inf")

        batch = sample_batch(train_data, args.batch_size, args.block_size, device, train_rng)
        optimizer.zero_grad(set_to_none=True)
        out = wrapper(
            batch["x"],
            batch["pulse_ids"],
            batch["stop_mask"],
            targets=batch["y"],
            role_labels=batch["role_labels"],
            role_valid=batch["role_valid"],
            evict_penalty=evict_pen,
        )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_([p for p in wrapper.parameters() if p.requires_grad], 1.0)
        optimizer.step()

        running_c += float(out["content_lm_loss"].item())
        running_n += 1

        if step % args.eval_interval == 0 or step == args.steps:
            ev = evaluate_modern(wrapper, val_data, args.batch_size, args.block_size, args.eval_batches, device)
            avg_tr = round(running_c / max(running_n, 1), 4)
            running_c = 0.0
            running_n = 0
            history.append({"step": step, "train_loss": avg_tr, **ev})

            r_str = (
                f" | router bal_acc={ev['router_balanced_acc_pct']:.1f}% "
                f"({ev['router_grab_f1_pct']:.1f}/{ev['router_flow_f1_pct']:.1f})"
                if ev["router_balanced_acc_pct"] is not None
                else ""
            )
            a_str = (
                f" | anchor_ppl={ev['anchor_recall_ppl']:.1f} (top10={ev['anchor_top10_pct']:.1f}%)"
                if ev["anchor_recall_ppl"] is not None
                else ""
            )
            print(
                f"  Step {step:3d}/{args.steps} | train_c={avg_tr:.4f} | "
                f"val_c={ev['val_content_loss']:.4f} (PPL {ev['val_content_ppl']:.2f}){a_str}{r_str}"
            )

    train_elapsed = round(time.perf_counter() - t0, 2)

    # Save portable lightweight Spot-n-Flow adapter artifact (.pt)
    adapter_path = None
    adapter_mb = None
    if args.save_adapters and attn_mode != "causal":
        adapter_path = os.path.join(out_dir, f"{arm_name}_adapter.pt")
        torch.save(
            {
                "base_model": args.model,
                "arm": arm_name,
                "attention_mode": attn_mode,
                "keep_recent_pulses": keep_w,
                "stop_token_str": STOP_TOKEN_STR,
                "stop_token_id": stop_token_id,
                "lora_rank": args.lora_rank,
                "gate_rank": args.gate_rank,
                "adapter_state_dict": wrapper.export_adapter_state(),
            },
            adapter_path,
        )
        adapter_mb = round(os.path.getsize(adapter_path) / (1024 * 1024), 2)
        print(f"  [Adapter Saved] {adapter_path} ({adapter_mb} MB)")

    # Autoregressive generation & physical KV-cache benchmark (on top of GQA!)
    generations = []
    for p_idx, prompt_text in enumerate(prompts):
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        gen_out = wrapper.generate_with_kv_trace(
            prompt_ids=p_ids,
            max_new_tokens=args.gen_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed + p_idx,
        )
        new_ids = gen_out["generated_ids"][len(p_ids) :]
        decoded = decode_hf_with_stop(tokenizer, gen_out["generated_ids"], stop_token_id)
        generations.append({
            "prompt": prompt_text,
            "decoded": decoded,
            "peak_kv": gen_out["peak_kv"],
            "mean_kv": gen_out["mean_kv"],
            "peak_kv_kb": gen_out["peak_kv_kb"],
            "mean_kv_kb": gen_out["mean_kv_kb"],
            "stop_resets": gen_out["stop_resets"],
            "tok_per_sec": gen_out["tok_per_sec"],
            "distinct_2": distinct_n(new_ids, 2),
            "kv_trace": gen_out["kv_trace"] if p_idx == 0 else None,
        })

    security_probe = run_restricted_flow_probe(wrapper, tokenizer, device)

    gs = {
        "avg_peak_kv": round(float(np.mean([g["peak_kv"] for g in generations])), 2),
        "avg_mean_kv": round(float(np.mean([g["mean_kv"] for g in generations])), 2),
        "avg_peak_kv_kb": round(float(np.mean([g["peak_kv_kb"] for g in generations])), 1),
        "avg_mean_kv_kb": round(float(np.mean([g["mean_kv_kb"] for g in generations])), 1),
        "avg_stop_resets": round(float(np.mean([g["stop_resets"] for g in generations])), 2),
        "avg_tok_per_sec": round(float(np.mean([g["tok_per_sec"] for g in generations])), 2),
        "avg_distinct_2": round(float(np.mean([g["distinct_2"] for g in generations])), 3),
    }

    # Free GPU VRAM cleanly before next arm
    del wrapper, hf_model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "attention_mode": attn_mode,
        "keep_recent_pulses": keep_w,
        "param_counts": p_stats,
        "adapter_mb": adapter_mb,
        "train_elapsed_sec": train_elapsed,
        "final": history[-1],
        "history": history,
        "generation_summary": gs,
        "generations": generations,
        "security_probe": security_probe,
    }


def save_modern_plots_and_report(
    out_dir: str,
    args: argparse.Namespace,
    meta: Dict,
    sparsity_w0: Dict,
    sparsity_w1: Dict,
    arm_results: Dict[str, Dict],
    equiv_diff: float,
):
    palette = {
        "causal": "#334155",
        "m_pulse": "#d97706",
        "m_pulse_w1": "#f59e0b",
        "spot_flow": "#2563eb",
        "spot_flow_w1": "#059669",
    }

    # 1. Loss & PPL curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for arm, res in arm_results.items():
        xs = [h["step"] for h in res["history"]]
        axes[0].plot(xs, [h["val_content_loss"] for h in res["history"]], marker="o", ms=4, label=arm, color=palette.get(arm))
        axes[1].plot(xs, [h["val_content_ppl"] for h in res["history"]], marker="o", ms=4, label=arm, color=palette.get(arm))
    axes[0].set_title(f"{args.model} — Val Content Loss ({args.dataset})")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy (excl. [STOP])")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title(f"{args.model} — Val Content Perplexity")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=160)
    plt.close(fig)

    # 2. KV-Cache Trace (on top of GQA)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for arm, res in arm_results.items():
        trace = res["generations"][0]["kv_trace"]
        if not trace:
            continue
        ax.plot([e["step"] for e in trace], [e["total_kv"] for e in trace], lw=2.0, label=arm, color=palette.get(arm))
        if arm == "spot_flow":
            sx = [e["step"] for e in trace if e["is_stop"]]
            sy = [e["total_kv"] for e in trace if e["is_stop"]]
            ax.scatter(sx, sy, color="#dc2626", s=26, zorder=5, label="[STOP] Eviction")
    ax.set_title(f"{args.model} (RoPE + GQA) — Physical KV-Cache Occupancy Over Generation")
    ax.set_xlabel("Token Step")
    ax.set_ylabel("Active + Compressed KV Slots Retained")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "kv_cache_trace.png"), dpi=160)
    plt.close(fig)

    # 3. Markdown report
    causal_kv = arm_results.get("causal", {}).get("generation_summary", {}).get("avg_mean_kv")
    lines = [
        f"# Stage 2 Modern Backbone Benchmark — `{args.model}` + Spot-n-Flow Adapter",
        "",
        f"- **Base Model:** `{args.model}` (100% Frozen Weights + LoRA `r={args.lora_rank}` + Low-Rank `SpotFlowCompressionGate` `r={args.gate_rank}`)",
        f"- **Dataset:** `{meta['dataset']}` (`{meta['num_units']:,}` units, `{meta['total_tokens']:,}` tokens, `{meta['total_pulses']:,}` pulses, mean `{meta['mean_grabs_per_pulse']}` Grabs/pulse)",
        f"- **Attention Pruned (`block_size={args.block_size}`):** `W=0` prunes **`{sparsity_w0['attention_pruned_pct']}%`** | `W=1` prunes **`{sparsity_w1['attention_pruned_pct']}%`**",
        f"- **RoPE+GQA Parallel vs. Physical KV-Eviction Self-Test:** PASS (`max_abs_diff = {equiv_diff:.2e}`)",
        "",
        "## 1. Quantitative Comparison (Pareto Frontier: Memory vs. Perplexity on Top of GQA)",
        "",
        "| Arm | Trainable Adapter | Val Content PPL | Cross-Pulse Anchor PPL (Top-10%) | Router BalAcc (GRAB/FLOW F1) | Mean KV (KB) | Peak KV (KB) | KV Savings | Distinct-2 | Speed |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for arm, res in arm_results.items():
        fin = res["final"]
        gs = res["generation_summary"]
        pc = res["param_counts"]
        r_cell = (
            f"{fin['router_balanced_acc_pct']:.1f}% ({fin['router_grab_f1_pct']:.1f}/{fin['router_flow_f1_pct']:.1f})"
            if fin.get("router_balanced_acc_pct") is not None
            else "—"
        )
        a_cell = (
            f"{fin['anchor_recall_ppl']:.1f} ({fin['anchor_top10_pct']:.1f}%)"
            if fin.get("anchor_recall_ppl") is not None
            else "—"
        )
        sav = f"{100.0 * (1.0 - gs['avg_mean_kv'] / causal_kv):.1f}%" if (causal_kv and arm != "causal") else ("baseline" if arm == "causal" else "—")
        lines.append(
            f"| `{arm}` | {pc['trainable_pct']}% ({pc['trainable_params']:,}) | {fin['val_content_ppl']:.2f} | "
            f"{a_cell} | {r_cell} | {gs['avg_mean_kv']:.1f} ({gs['avg_mean_kv_kb']:.0f} KB) | "
            f"{gs['avg_peak_kv']:.1f} ({gs['avg_peak_kv_kb']:.0f} KB) | {sav} | {gs['avg_distinct_2']:.3f} | {gs['avg_tok_per_sec']:.1f} tok/s |"
        )

    lines.extend([
        "",
        "## 2. Diagnostic Figures",
        "",
        f"![Loss & Perplexity Curves]({os.path.join(out_dir, 'loss_curves.png')})",
        "",
        f"![KV-Cache Trace]({os.path.join(out_dir, 'kv_cache_trace.png')})",
        "",
        "## 3. Multi-Sentence Restricted-Flow Cyber-Exfiltration Probe (Dossier §3B)",
        "",
    ])
    for arm, res in arm_results.items():
        if not res.get("security_probe"):
            continue
        lines.append(f"### Router Probe (`{arm}`)")
        for pr in res["security_probe"]:
            lines.append(
                f"- **{pr['name']}**: Expected `{pr['expected']}` → Detected **`{pr['detected']}`** "
                f"(`signals={pr['signals']}`)"
            )
            lines.append(f"  - Trace: `{pr['trace']}`")
        lines.append("")

    lines.append("## 4. Side-by-Side Generations")
    lines.append("")
    num_p = len(next(iter(arm_results.values()))["generations"])
    for p_idx in range(min(num_p, 3)):
        pt = next(iter(arm_results.values()))["generations"][p_idx]["prompt"]
        lines.append(f"### Prompt {p_idx + 1}: `{pt.replace(chr(10), ' / ')}`")
        lines.append("")
        for arm, res in arm_results.items():
            g = res["generations"][p_idx]
            lines.append(f"**`{arm}`** *(mean KV={g['mean_kv']}, peak KV={g['peak_kv']}, stops={g['stop_resets']}, distinct-2={g['distinct_2']})*:")
            lines.append("```text")
            lines.append(g["decoded"].strip())
            lines.append("```")
            lines.append("")

    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Stage 2 Modern Open-Weight Spot-n-Flow Adapter Benchmark")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Any ungated HF Qwen2.5/Llama-3/Mistral model")
    ap.add_argument("--dataset", default="shakespeare")
    ap.add_argument("--input-txt", default=None)
    ap.add_argument("--data-root", default="spot_flow_bench/data")
    ap.add_argument("--results-root", default="spot_flow_bench/results")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["causal", "spot_flow", "spot_flow_w1"],
        choices=["causal", "m_pulse", "m_pulse_w1", "spot_flow", "spot_flow_w1"],
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--gate-rank", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gate-lr-mult", type=float, default=5.0)
    ap.add_argument("--role-loss-weight", type=float, default=0.5)
    ap.add_argument("--mask-anneal-steps", type=int, default=-1)
    ap.add_argument("--gen-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--save-adapters", action="store_true", help="Save portable Spot-n-Flow .pt adapter checkpoints")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    equiv_diff = verify_modern_equivalence()
    print(f"[Self-Test] Modern RoPE+GQA Parallel M_pulse(W=0,1)+CompressionGate vs KV-Eviction PASS (diff={equiv_diff:.2e})")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.add_special_tokens({"additional_special_tokens": [STOP_TOKEN_STR]})
    stop_token_id = int(tokenizer.convert_tokens_to_ids(STOP_TOKEN_STR))
    print(f"[Tokenizer] Loaded {args.model} | vocab={len(tokenizer):,} | STOP_TOKEN_ID={stop_token_id}")

    safe_model = args.model.replace("/", "_")
    data_dir = os.path.join(args.data_root, f"{args.dataset}_{safe_model}")
    train_data, val_data, meta = encode_corpus_for_hf_tokenizer(
        dataset_name=args.dataset,
        input_txt=args.input_txt,
        tokenizer=tokenizer,
        stop_token_id=stop_token_id,
        out_dir=data_dir,
    )
    print(
        f"[Corpus] {meta['dataset']}: train={meta['train_tokens']:,} | val={meta['val_tokens']:,} | "
        f"pulses={meta['total_pulses']:,} | mean Grabs/pulse={meta['mean_grabs_per_pulse']}"
    )

    valid_roles = train_data["role_labels"][train_data["role_valid"]]
    n_grab = float((valid_roles >= 0.5).sum().item())
    n_flow = float((valid_roles < 0.5).sum().item())
    auto_pos_weight = n_flow / max(n_grab, 1.0)
    print(f"[Router Balance] GRAB={int(n_grab):,} | FLOW={int(n_flow):,} | auto pos_weight={auto_pos_weight:.3f}")

    sp_rng = torch.Generator()
    sp_rng.manual_seed(99)
    sp_batch = sample_batch(val_data, 16, args.block_size, torch.device("cpu"), sp_rng)
    sparsity_w0 = compute_windowed_mask_sparsity(sp_batch["pulse_ids"], sp_batch["stop_mask"], keep_recent_pulses=0)
    sparsity_w1 = compute_windowed_mask_sparsity(sp_batch["pulse_ids"], sp_batch["stop_mask"], keep_recent_pulses=1)
    print(
        f"[Mask Sparsity @ {args.block_size}] W=0 prunes {sparsity_w0['attention_pruned_pct']}% | "
        f"W=1 prunes {sparsity_w1['attention_pruned_pct']}%"
    )

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.dataset == "shakespeare":
        prompts = DEFAULT_SHAKESPEARE_PROMPTS[:3]
    elif args.dataset.startswith("russell"):
        prompts = DEFAULT_RUSSELL_PROMPTS[:3]
    else:
        prompts = ["The "]

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.abspath(os.path.join(args.results_root, f"{args.dataset}_{safe_model}_{ts}"))
    os.makedirs(out_dir, exist_ok=True)

    arm_results: Dict[str, Dict] = {}
    for arm_name in args.arms:
        arm_results[arm_name] = run_arm(
            arm_name=arm_name,
            args=args,
            tokenizer=tokenizer,
            stop_token_id=stop_token_id,
            train_data=train_data,
            val_data=val_data,
            device=device,
            prompts=prompts,
            auto_pos_weight=auto_pos_weight,
            out_dir=out_dir,
        )

    save_modern_plots_and_report(out_dir, args, meta, sparsity_w0, sparsity_w1, arm_results, equiv_diff)

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": ts,
                "device": str(device),
                "args": vars(args),
                "dataset_meta": meta,
                "sparsity_w0": sparsity_w0,
                "sparsity_w1": sparsity_w1,
                "equivalence_max_diff": equiv_diff,
                "arms": arm_results,
            },
            f,
            indent=2,
        )

    print(f"\n[Complete] Stage 2 report & plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
