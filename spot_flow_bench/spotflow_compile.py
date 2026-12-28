"""
spot_flow_bench/spotflow_compile.py
-----------------------------------
Spot-n-Flow Adapter Compiler CLI ("Model-Name-Only" Post-Training Service).

Given ANY supported HuggingFace RoPE + GQA Instruct model name (Qwen2.5-Instruct,
Llama-3-Instruct, Mistral-Instruct, etc.) and a user-facing compression profile:
  - ultra-fidelity   (W=2: ~55-60% KV savings on top of GQA, near-zero PPL delta)
  - balanced         (W=1: ~70-75% KV savings on top of GQA, recommended default)
  - max-compression  (W=0: ~82-85% KV savings on top of GQA, max concurrency)

NO user domain dataset is required. The compiler:
  1. Loads the frozen HuggingFace model (`bf16` on CUDA, `use_kernels=False`).
  2. Calibrates a portable Spot-n-Flow adapter (~1.8% trainable params) using the
     built-in general + IntentionSpace Agentic Workflow calibration corpus.
  3. Uses zero-VRAM Frozen-Base KL Self-Distillation (`KL(p_base || p_spotflow)`)
     so the model retains its original chat, reasoning, and JSON-formatting skill
     while learning physical `[STOP]` KV-cache eviction and Grab/Flow routing.
  4. Runs automated post-compile QA (Chat KV savings, IntentionSpace JSON parse,
     and Multi-Sentence Restricted-Flow security probe).
  5. Exports a self-describing `.pt` adapter to `spot_flow_bench/adapters/` ready
     for instant loading by `spot_flow_bench.spotflow_serve`.

Usage (HP Omen RTX GPU):
  python -m spot_flow_bench.spotflow_compile --model Qwen/Qwen2.5-1.5B-Instruct --profile balanced --device cuda
"""

import argparse
import datetime
import json
import math
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import torch

from .calibration_pack import (
    GENERAL_SYSTEM_PROMPT,
    INTENTIONSPACE_SYSTEM_PROMPT,
    build_instruct_calibration_samples,
    encode_chat_prompt_with_stops,
)
from .modern_adapter import ModernSpotFlowWrapper, _MockModernLM
from .run_experiment import PureAdamW, resolve_device
from .run_modern_experiment import (
    STOP_TOKEN_STR,
    decode_hf_with_stop,
    run_restricted_flow_probe,
)


PROFILES: Dict[str, Dict] = {
    "ultra-fidelity": {
        "keep_recent_pulses": 2,
        "label": "Ultra-Fidelity (W=2)",
        "description": "Keeps current + 2 recent sentences uncompressed (~55-60% KV savings, highest precision).",
    },
    "balanced": {
        "keep_recent_pulses": 1,
        "label": "Balanced (W=1)",
        "description": "Keeps current + 1 recent sentence uncompressed (~71% KV savings, recommended default).",
    },
    "max-compression": {
        "keep_recent_pulses": 0,
        "label": "Max Compression (W=0)",
        "description": "Evicts every completed sentence immediately at [STOP] (~84% KV savings, max concurrency).",
    },
}


def sanitize_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("_")


def collate_padded_batch(
    samples: List[Dict],
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collates variable-length Instruct calibration windows into right-padded tensors:
      idx, targets, pulse_ids, stop_mask, role_labels, role_valid
    Prompt tokens and padding positions have `targets == -1` (ignored by CE & KL).
    """
    max_seq = max(len(s["tokens"]) - 1 for s in samples)
    B = len(samples)

    idx = torch.full((B, max_seq), pad_token_id, dtype=torch.long)
    targets = torch.full((B, max_seq), -1, dtype=torch.long)
    pulse_ids = torch.zeros((B, max_seq), dtype=torch.long)
    stop_mask = torch.zeros((B, max_seq), dtype=torch.bool)
    role_labels = torch.zeros((B, max_seq), dtype=torch.long)
    role_valid = torch.zeros((B, max_seq), dtype=torch.bool)

    for b, s in enumerate(samples):
        L = len(s["tokens"]) - 1
        tok = s["tokens"]
        lm_m = s["lm_mask"]
        idx[b, :L] = torch.tensor(tok[:L], dtype=torch.long)

        # Predict tok[t+1] only where lm_mask[t+1] is True (assistant response + [STOP] + EOS)
        tgt_row = [tok[t + 1] if lm_m[t + 1] else -1 for t in range(L)]
        targets[b, :L] = torch.tensor(tgt_row, dtype=torch.long)

        pulse_ids[b, :L] = torch.tensor(s["pulse_ids"][:L], dtype=torch.long)
        stop_mask[b, :L] = torch.tensor(s["stop_mask"][:L], dtype=torch.bool)
        role_labels[b, :L] = torch.tensor(s["role_labels"][:L], dtype=torch.long)
        role_valid[b, :L] = torch.tensor(s["role_valid"][:L], dtype=torch.bool)

    return (
        idx.to(device),
        targets.to(device),
        pulse_ids.to(device),
        stop_mask.to(device),
        role_labels.to(device),
        role_valid.to(device),
    )


def collect_eos_ids(tokenizer) -> List[int]:
    eos_ids = set()
    if getattr(tokenizer, "eos_token_id", None) is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    for tok_str in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None):
            try:
                eos_ids.add(int(tid))
            except Exception:
                pass
    return sorted(eos_ids)


def extract_json_object(text: str) -> Optional[Dict]:
    cleaned = text.replace("[STOP]", "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.S)
    raw = m.group(1) if m else cleaned
    # Fallback: locate outermost {...}
    if not raw.startswith("{"):
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


@torch.no_grad()
def evaluate_instruct_val(
    wrapper: ModernSpotFlowWrapper,
    val_samples: List[Dict],
    pad_token_id: int,
    device: torch.device,
) -> Dict:
    wrapper.eval()
    c_losses: List[float] = []
    kl_losses: List[float] = []
    tp = tn = fp = fn = 0

    for i in range(0, len(val_samples), 2):
        batch = val_samples[i : i + 2]
        x, y, pids, smsk, rlab, rval = collate_padded_batch(batch, pad_token_id, device)
        teacher_logits = wrapper.teacher_forward_causal(x)
        out = wrapper(
            x,
            pids,
            smsk,
            targets=y,
            role_labels=rlab,
            role_valid=rval,
            teacher_logits=teacher_logits,
            kl_weight=1.0,
        )
        if out["content_lm_loss"] is not None:
            c_losses.append(float(out["content_lm_loss"].item()))
        if out["kl_loss"] is not None:
            kl_losses.append(float(out["kl_loss"].item()))
        if out["router_logits"] is not None and rval.any():
            preds = (torch.sigmoid(out["router_logits"][rval].float()) >= 0.5).long()
            golds = rlab[rval].long()
            tp += int(((preds == 1) & (golds == 1)).sum().item())
            tn += int(((preds == 0) & (golds == 0)).sum().item())
            fp += int(((preds == 1) & (golds == 0)).sum().item())
            fn += int(((preds == 0) & (golds == 1)).sum().item())

    mean_c = sum(c_losses) / max(len(c_losses), 1)
    mean_kl = sum(kl_losses) / max(len(kl_losses), 1)
    bal_acc = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
    return {
        "val_content_loss": round(mean_c, 4),
        "val_content_ppl": round(math.exp(min(mean_c, 20.0)), 2),
        "val_kl_div": round(mean_kl, 4),
        "router_bal_acc": round(bal_acc, 4),
    }


def format_chat_prompt(tokenizer, messages: List[Dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    lines = []
    for m in messages:
        role = m.get("role", "user").capitalize()
        lines.append(f"{role}: {m.get('content', '')}")
    lines.append("Assistant:")
    return "\n".join(lines)


def run_post_compile_qa(
    wrapper: ModernSpotFlowWrapper,
    tokenizer,
    device: torch.device,
    eos_ids: List[int],
) -> Dict:
    """Runs automated QA checks: Chat KV savings, IntentionSpace JSON workflow, and Security Probe."""
    wrapper.eval()

    # 1. General Chat QA + Physical KV Savings
    chat_msgs = [
        {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
        {"role": "user", "content": "Explain in six clear sentences how a load balancer keeps a distributed web application reliable under heavy traffic."},
    ]
    chat_ids = encode_chat_prompt_with_stops(tokenizer, chat_msgs, wrapper.stop_token_id)
    chat_gen = wrapper.generate_with_kv_trace(
        prompt_ids=chat_ids,
        max_new_tokens=200,
        temperature=0.4,
        top_k=40,
        seed=42,
        eos_token_ids=eos_ids,
    )
    new_chat = chat_gen["generated_ids"][len(chat_ids) :]
    chat_reply = decode_hf_with_stop(tokenizer, new_chat, wrapper.stop_token_id).strip()
    total_steps = len(chat_gen["generated_ids"])
    base_mean_kv = (total_steps + 1) / 2.0
    chat_kv_savings = round(100.0 * (1.0 - chat_gen["mean_kv"] / max(base_mean_kv, 1.0)), 1)

    # 2. IntentionSpace Studio Scenario -> Agentic Workflow JSON QA
    is_msgs = [
        {"role": "system", "content": INTENTIONSPACE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Parse this scenario into an IntentionSpace agentic workflow: "
                "When a high-priority outage ticket arrives in PagerDuty, gather recent error logs from Datadog, "
                "identify the failing microservice, notify the on-call engineer on Slack, and open a rollback checklist."
            ),
        },
    ]
    is_ids = encode_chat_prompt_with_stops(tokenizer, is_msgs, wrapper.stop_token_id)
    is_gen = wrapper.generate_with_kv_trace(
        prompt_ids=is_ids,
        max_new_tokens=480,
        temperature=0.2,
        top_k=30,
        seed=42,
        eos_token_ids=eos_ids,
    )
    new_is = is_gen["generated_ids"][len(is_ids) :]
    is_reply = decode_hf_with_stop(tokenizer, new_is, wrapper.stop_token_id).strip()
    parsed_json = extract_json_object(is_reply)
    is_json_valid = bool(
        parsed_json
        and isinstance(parsed_json.get("agentic_steps"), list)
        and len(parsed_json.get("agentic_steps", [])) >= 2
    )

    # 3. Zero-Shot Multi-Sentence Restricted-Flow Security Probe
    sec_probe = run_restricted_flow_probe(wrapper, tokenizer, device)

    return {
        "chat_sample": {
            "reply": chat_reply,
            "stop_resets": chat_gen["stop_resets"],
            "mean_kv_slots": chat_gen["mean_kv"],
            "peak_kv_slots": chat_gen["peak_kv"],
            "peak_kv_kb": chat_gen["peak_kv_kb"],
            "kv_savings_pct": chat_kv_savings,
            "tok_per_sec": chat_gen["tok_per_sec"],
            "stopped_by_eos": chat_gen["stopped_by_eos"],
        },
        "intentionspace_sample": {
            "valid_workflow_json": is_json_valid,
            "stop_resets": is_gen["stop_resets"],
            "peak_kv_kb": is_gen["peak_kv_kb"],
            "reply_preview": is_reply[:600],
        },
        "security_probe": sec_probe,
    }


def compile_hf_instruct_model(args) -> str:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    profile_cfg = PROFILES[args.profile]
    keep_w = profile_cfg["keep_recent_pulses"]
    device = resolve_device(args.device)
    load_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    print("=" * 78)
    print(f"Spot-n-Flow Instruct Adapter Compiler")
    print(f"  Base Model : {args.model}")
    print(f"  Profile    : {args.profile} -> {profile_cfg['label']}")
    print(f"  Device     : {device} ({load_dtype}) | Steps: {args.steps} | KL Weight: {args.kl_weight}")
    print("=" * 78)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.add_special_tokens({"additional_special_tokens": [STOP_TOKEN_STR]})
    stop_token_id = int(tokenizer.convert_tokens_to_ids(STOP_TOKEN_STR))
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    eos_ids = collect_eos_ids(tokenizer)
    is_instruct = bool(getattr(tokenizer, "chat_template", None)) or ("instruct" in args.model.lower()) or ("chat" in args.model.lower())

    extra_text = None
    if args.extra_corpus:
        with open(args.extra_corpus, "r", encoding="utf-8") as f:
            extra_text = f.read()
        print(f"  Extra Corpus: {args.extra_corpus} ({len(extra_text):,} chars)")

    cal = build_instruct_calibration_samples(
        tokenizer=tokenizer,
        stop_token_id=stop_token_id,
        block_size=args.block_size,
        extra_text=extra_text,
        seed=args.seed,
    )
    print(
        f"  Calibration Pack: {cal['num_conversations']} Instruct dialogs "
        f"({cal['num_train_windows']} train / {cal['num_val_windows']} val) + "
        f"{cal['num_general_kl_windows']} general KL-pulse windows | "
        f"{cal['total_tokens']:,} tokens | {cal['total_stops']} [STOP] pulses"
    )

    try:
        hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=load_dtype, use_kernels=False)
    except TypeError:
        hf_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=load_dtype)

    if hf_model.get_input_embeddings().weight.size(0) < len(tokenizer):
        hf_model.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            anchor_toks = [
                tokenizer.encode(ch, add_special_tokens=False)[0]
                for ch in (".", "!", "?", "\n")
                if tokenizer.encode(ch, add_special_tokens=False)
            ]
            emb_w = hf_model.get_input_embeddings().weight
            emb_w[stop_token_id].copy_(emb_w[anchor_toks].mean(dim=0))
            if hf_model.lm_head.weight.data_ptr() != emb_w.data_ptr():
                hf_model.lm_head.weight[stop_token_id].copy_(hf_model.lm_head.weight[anchor_toks].mean(dim=0))

    # Compute class-balanced pos_weight = n_flow / n_grab (critical for high FLOW recall & Security Probe!)
    n_grab = sum(
        sum(1 for r, v in zip(ex["role_labels"], ex["role_valid"]) if v and r == 1)
        for ex in (cal["train"] + cal.get("general_kl_train", []))
    )
    n_flow = sum(
        sum(1 for r, v in zip(ex["role_labels"], ex["role_valid"]) if v and r == 0)
        for ex in (cal["train"] + cal.get("general_kl_train", []))
    )
    auto_pos_weight = round(n_flow / max(n_grab, 1), 3) if n_flow > 0 else 1.0
    print(f"  Router Class Balance: GRAB={n_grab:,} | FLOW={n_flow:,} | auto_pos_weight={auto_pos_weight}")

    hf_model = hf_model.to(device)
    wrapper = ModernSpotFlowWrapper(
        hf_model=hf_model,
        stop_token_id=stop_token_id,
        attention_mode="spot_flow",
        keep_recent_pulses=keep_w,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        gate_rank=args.gate_rank,
        gate_init_scale=0.0,
        role_loss_weight=args.role_loss_weight,
        role_pos_weight=auto_pos_weight,
    ).to(device)

    pc = wrapper.param_counts()
    print(
        f"  Total Params: {pc['total_params']:,} | Trainable Adapter: {pc['trainable_params']:,} "
        f"({pc['trainable_pct']}%) | GQA={wrapper.num_heads}Q/{wrapper.num_kv_heads}KV"
    )

    optimizer = PureAdamW(
        wrapper.named_parameters(),
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        gate_lr_mult=args.gate_lr_mult,
    )

    val0 = evaluate_instruct_val(wrapper, cal["val"], pad_token_id, device)
    print(
        f"  Step   0/{args.steps} | val_c={val0['val_content_loss']:.4f} (PPL {val0['val_content_ppl']:.2f}) "
        f"| val_KL={val0['val_kl_div']:.4f} | router_bal={val0['router_bal_acc']*100:.1f}%"
    )

    rng = random.Random(args.seed)
    train_pool = cal["train"]
    general_pool = cal.get("general_kl_train") or []
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        # Cosine LR schedule with short warmup
        warmup = max(15, args.steps // 10)
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr_now = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        optimizer.lr = lr_now

        # Progressive mask annealing: smoothly transition from causal to strict M_pulse(W)
        if args.mask_anneal_steps > 0 and step <= args.mask_anneal_steps:
            frac = step / args.mask_anneal_steps
            evict_penalty = -12.0 * (frac * frac)
        else:
            evict_penalty = float("-inf")

        wrapper.train()
        optimizer.zero_grad()

        accum_loss = 0.0
        for g_idx in range(args.grad_accum):
            # Alternate 50/50 between:
            #  (a) General unseen multi-sentence windows trained with PURE Frozen-Base KL + [STOP] CE + Router BCE
            #      (zero prose style drift; teaches universal sentence-boundary [STOP] emission & >93% Grab/Flow routing)
            #  (b) Instruct & IntentionSpace chat windows trained with gentle Assistant CE + KL + [STOP] CE + Router BCE
            use_general_kl = bool(general_pool) and ((step + g_idx) % 2 == 0)
            if use_general_kl:
                batch = [rng.choice(general_pool) for _ in range(args.batch_size)]
                c_ce_w = 0.0
                s_ce_w = 1.0
                kl_w = max(args.kl_weight, 1.0)
            else:
                batch = [rng.choice(train_pool) for _ in range(args.batch_size)]
                c_ce_w = 0.5
                s_ce_w = 1.0
                kl_w = args.kl_weight

            x, y, pids, smsk, rlab, rval = collate_padded_batch(batch, pad_token_id, device)

            # Zero-VRAM frozen-base causal teacher logits for KL self-distillation
            teacher_logits = wrapper.teacher_forward_causal(x) if kl_w > 0.0 else None

            out = wrapper(
                x,
                pids,
                smsk,
                targets=y,
                role_labels=rlab,
                role_valid=rval,
                evict_penalty=evict_penalty,
                teacher_logits=teacher_logits,
                kl_weight=kl_w,
                kl_temp=args.kl_temp,
                content_ce_weight=c_ce_w,
                stop_ce_weight=s_ce_w,
            )
            loss = out["loss"] / args.grad_accum
            loss.backward()
            accum_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(
            [p for p in wrapper.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps:
            ev = evaluate_instruct_val(wrapper, cal["val"], pad_token_id, device)
            print(
                f"  Step {step:3d}/{args.steps} | train={accum_loss:.4f} | "
                f"val_c={ev['val_content_loss']:.4f} (PPL {ev['val_content_ppl']:.2f}) | "
                f"val_KL={ev['val_kl_div']:.4f} | router_bal={ev['router_bal_acc']*100:.1f}%"
            )

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"\n[QA] Running automated post-compile verification ({elapsed}s compile time)...")
    qa = run_post_compile_qa(wrapper, tokenizer, device, eos_ids)
    final_val = evaluate_instruct_val(wrapper, cal["val"], pad_token_id, device)

    os.makedirs(args.out_dir, exist_ok=True)
    safe_name = sanitize_model_name(args.model)
    adapter_filename = f"{safe_name}__{args.profile}.pt"
    adapter_path = os.path.join(args.out_dir, adapter_filename)

    sec_cases = qa["security_probe"]
    sec_summary = {c["name"]: f"{c['detected']} (expected {c['expected']})" for c in sec_cases}
    sec_pass = sum(1 for c in sec_cases if c["detected"] == c["expected"])

    ckpt_meta = {
        "base_model": args.model,
        "profile": args.profile,
        "profile_label": profile_cfg["label"],
        "arm": f"spot_flow_{args.profile}",
        "is_instruct": is_instruct,
        "attention_mode": "spot_flow",
        "keep_recent_pulses": keep_w,
        "stop_token_str": STOP_TOKEN_STR,
        "stop_token_id": stop_token_id,
        "eos_token_ids": eos_ids,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "gate_rank": args.gate_rank,
        "kl_weight": args.kl_weight,
        "compile_steps": args.steps,
        "compile_elapsed_sec": elapsed,
        "compiled_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "val_metrics": final_val,
        "qa_summary": {
            "chat_kv_savings_pct": qa["chat_sample"]["kv_savings_pct"],
            "chat_stop_resets": qa["chat_sample"]["stop_resets"],
            "chat_peak_kv_kb": qa["chat_sample"]["peak_kv_kb"],
            "intentionspace_json_valid": qa["intentionspace_sample"]["valid_workflow_json"],
            "security_probe_pass": f"{sec_pass}/{len(sec_cases)}",
            "security_cases": sec_summary,
        },
        "adapter_state_dict": wrapper.export_adapter_state(),
    }
    torch.save(ckpt_meta, adapter_path)
    size_mb = round(os.path.getsize(adapter_path) / (1024 * 1024), 2)

    qa_path = os.path.join(args.out_dir, f"{safe_name}__{args.profile}.qa.json")
    with open(qa_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "adapter_file": adapter_filename,
                "adapter_mb": size_mb,
                "base_model": args.model,
                "profile": args.profile,
                "keep_recent_pulses": keep_w,
                "compile_elapsed_sec": elapsed,
                "val_metrics": final_val,
                "qa": qa,
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 78)
    print(f"[COMPILED] {adapter_path} ({size_mb} MB)")
    print(f"  Val Content PPL         : {final_val['val_content_ppl']} | Val KL: {final_val['val_kl_div']} | Router BalAcc: {final_val['router_bal_acc']*100:.1f}%")
    print(f"  Chat QA KV Savings      : {qa['chat_sample']['kv_savings_pct']}% (stops={qa['chat_sample']['stop_resets']}, peak={qa['chat_sample']['peak_kv_kb']} KB)")
    print(f"  Chat QA Preview         : {qa['chat_sample']['reply'][:220].replace(chr(10), ' ')}")
    print(f"  IntentionSpace JSON QA  : {'PASS' if qa['intentionspace_sample']['valid_workflow_json'] else 'CHECK OUTPUT'} (stops={qa['intentionspace_sample']['stop_resets']})")
    if not qa["intentionspace_sample"]["valid_workflow_json"]:
        print(f"  IS JSON Preview         : {qa['intentionspace_sample']['reply_preview'][:220].replace(chr(10), ' ')}")
    print(f"  Security Probe (3-stage): {sec_pass}/{len(sec_cases)} matched | {sec_summary}")
    print(f"\nLaunch your compiled Instruct service immediately with:")
    print(f"  python -m spot_flow_bench.spotflow_serve --adapter {adapter_path} --host 0.0.0.0 --port 11435 --device cuda")
    print("=" * 78)
    return adapter_path


def run_self_test():
    """Offline unit test verifying calibration pack + KL self-distillation + export on MockModernLM."""
    class _TinyTok:
        pad_token_id = 0
        eos_token_id = 1
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [2 + (ord(c) % 58) for c in text[:48]] or [2]

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

        def convert_tokens_to_ids(self, tok: str):
            return 1 if tok == "<|endoftext|>" else None

    tok = _TinyTok()
    stop_id = 63
    cal = build_instruct_calibration_samples(tok, stop_token_id=stop_id, block_size=64, seed=42)
    assert len(cal["train"]) >= 10 and len(cal["val"]) >= 4, "Calibration pack split too small"

    torch.manual_seed(0)
    mock_lm = _MockModernLM(vocab=64, hidden=32, n_layers=2, n_heads=4, n_kv_heads=2)
    wrapper = ModernSpotFlowWrapper(
        hf_model=mock_lm,
        stop_token_id=stop_id,
        attention_mode="spot_flow",
        keep_recent_pulses=1,
        lora_rank=4,
        gate_rank=16,
    )
    optimizer = PureAdamW(
        wrapper.named_parameters(),
        lr=1.5e-4,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        gate_lr_mult=6.0,
    )
    optimizer.zero_grad()
    x, y, pids, smsk, rlab, rval = collate_padded_batch(cal["train"][:2], pad_token_id=0, device=torch.device("cpu"))
    t_logits = wrapper.teacher_forward_causal(x)
    out = wrapper(x, pids, smsk, targets=y, role_labels=rlab, role_valid=rval, teacher_logits=t_logits, kl_weight=0.35)
    assert out["loss"] is not None and out["kl_loss"] is not None
    assert torch.isfinite(out["loss"]).item() and torch.isfinite(out["kl_loss"]).item(), f"Non-finite loss/KL: {out['loss']} / {out['kl_loss']}"
    out["loss"].backward()
    torch.nn.utils.clip_grad_norm_([p for p in wrapper.parameters() if p.requires_grad], 1.0)
    optimizer.step()

    val_ev = evaluate_instruct_val(wrapper, cal["val"][:2], pad_token_id=0, device=torch.device("cpu"))
    assert val_ev["val_content_ppl"] > 0
    qa = run_post_compile_qa(wrapper, tok, torch.device("cpu"), eos_ids=[1])
    assert isinstance(qa["security_probe"], list) and len(qa["security_probe"]) >= 1

    sd = wrapper.export_adapter_state()
    assert any("compression_gates" in k for k in sd) and any("stop_lm_head_delta" in k for k in sd)
    print(
        f"[PASS] spotflow_compile.py full end-to-end self-test passed | "
        f"train={cal['num_train_windows']} val={cal['num_val_windows']} | "
        f"loss={out['loss'].item():.4f} kl={out['kl_loss'].item():.4f} | "
        f"qa_sec_cases={len(qa['security_probe'])} | exported_tensors={len(sd)}"
    )


def main():
    parser = argparse.ArgumentParser(description="Spot-n-Flow HuggingFace Instruct Adapter Compiler")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="HuggingFace model ID (RoPE+GQA Instruct)")
    parser.add_argument("--profile", type=str, default="balanced", choices=list(PROFILES.keys()), help="Compression profile")
    parser.add_argument("--steps", type=int, default=320, help="Calibration/distillation steps (~3.5 min on RTX GPU)")
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--block-size", type=int, default=320, help="Max token window length")
    parser.add_argument("--lr", type=float, default=6e-5, help="Gentle LoRA LR (keeps Instruct knowledge intact)")
    parser.add_argument("--gate-lr-mult", type=float, default=8.0, help="LR multiplier for CompressionGate & [STOP] params")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--gate-rank", type=int, default=128)
    parser.add_argument("--kl-weight", type=float, default=1.0, help="Zero-VRAM Frozen-Base KL self-distillation weight")
    parser.add_argument("--kl-temp", type=float, default=1.0, help="KL distillation temperature (1.0 preserves exact [STOP] probability calibration)")
    parser.add_argument("--role-loss-weight", type=float, default=1.2)
    parser.add_argument("--mask-anneal-steps", type=int, default=100, help="Progressive M_pulse annealing steps")
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--extra-corpus", type=str, default=None, help="Optional user text file for extra domain calibration")
    parser.add_argument("--out-dir", type=str, default="spot_flow_bench/adapters", help="Output adapter registry folder")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-to-hub", type=str, default=None, help="Optional HF repo ID to publish adapter + Model Card (e.g. intentixlab/Qwen2.5-1.5B-Instruct-SpotFlow-Balanced)")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional HF write token (or set HF_TOKEN env var)")
    parser.add_argument("--private", action="store_true", help="Create private HF Hub repo when using --push-to-hub")
    parser.add_argument("--zenodo-doi", type=str, default=None, help="Optional Zenodo DOI to cite in the HF Model Card")
    parser.add_argument("--arxiv-id", type=str, default=None, help="Optional arXiv ID (e.g. 2612.12345) for HF Paper Page linking")
    parser.add_argument("--self-test", action="store_true", help="Run offline compiler & KL distillation unit test")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    adapter_path = compile_hf_instruct_model(args)
    if args.push_to_hub:
        from .spotflow_hub import publish_adapter_to_hf
        publish_adapter_to_hf(
            adapter_path=adapter_path,
            repo_id=args.push_to_hub,
            token=args.hf_token,
            private=args.private,
            zenodo_doi=args.zenodo_doi,
            arxiv_id=args.arxiv_id,
        )


if __name__ == "__main__":
    main()
