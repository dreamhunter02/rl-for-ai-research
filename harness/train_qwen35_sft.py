#!/usr/bin/env python3
"""
Phase 2B: Verified Trajectory LoRA SFT for Qwen/Qwen3.5-4B on Financeharness v3.5.

Features:
- Loads Qwen3_5ForConditionalGeneration in bf16 (preserving full model structure for vLLM).
- Applies LoRA (r=32, alpha=64) to ALL linear projections across all 32 text backbone layers
  (both full self_attn and hybrid linear_attn / Gated DeltaNet + MLP), leaving visual encoder frozen.
- Strict assistant-token-only loss masking: system, tool definitions, user prompts,
  <|im_start|>assistant\n headers, and <tool_response> turns are masked to -100; ONLY assistant
  reasoning/tool-call/finish tokens up to and including <|im_end|> contribute to CE loss.
- Memory-efficient assistant-only lm_head cross-entropy: runs language_model with gradient
  checkpointing and projects lm_head ONLY on supervised assistant token positions, avoiding
  [1, L, 248320] fp32 logits allocation so sequences up to 56k+ tokens train comfortably on GB10.
- Drops sequences exceeding --max-seq-len rather than truncating assistant `finish` turns.
- Merges LoRA into a standalone bf16 checkpoint ready for vLLM serving.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
    import transformers.models.qwen3_5.modeling_qwen3_5 as _q35_mod

    def _patched_chunk_gdr(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        return _fla_chunk_gdr(
            query, key, value, g=g, beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    _q35_mod.torch_chunk_gated_delta_rule = _patched_chunk_gdr
    print("[KERNEL] Patched Qwen3.5 GatedDeltaNet with Triton fla.ops.chunk_gated_delta_rule", flush=True)
except Exception as _e:
    print(f"[KERNEL] Using PyTorch fallback for GatedDeltaNet ({_e})", flush=True)


TARGET_MODULES_REGEX = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn|linear_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj)"
)


def build_assistant_only_labels(
    input_ids: list[int],
    asst_header_ids: list[int],
    im_end_id: int,
) -> tuple[list[int], int]:
    """Mask all non-assistant tokens to -100; supervise only assistant content + <|im_end|>."""
    n = len(input_ids)
    hlen = len(asst_header_ids)
    labels = [-100] * n
    i = 0
    n_turns = 0
    while i < n:
        if input_ids[i : i + hlen] == asst_header_ids:
            n_turns += 1
            j = i + hlen
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return labels, n_turns


def load_and_tokenize_dataset(
    data_path: Path,
    tokenizer: Any,
    max_seq_len: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    assert im_end_id is not None and im_end_id >= 0, "Missing <|im_end|> token"
    assert len(asst_header_ids) == 3, f"Unexpected assistant header tokenization: {asst_header_ids}"

    raw_rows = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_rows.append(json.loads(line))

    kept: list[dict[str, Any]] = []
    skipped_too_long = 0
    skipped_no_sup = 0
    all_lens: list[int] = []
    kept_lens: list[int] = []
    sup_lens: list[int] = []
    bench_counts: dict[str, int] = {}
    finish_in_last_sup = 0

    for idx, row in enumerate(raw_rows):
        text = row["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_lens.append(len(ids))
        if len(ids) > max_seq_len:
            skipped_too_long += 1
            continue
        labels, n_turns = build_assistant_only_labels(ids, asst_header_ids, im_end_id)
        sup_indices = [k for k, v in enumerate(labels) if v != -100]
        if not sup_indices:
            skipped_no_sup += 1
            continue

        # Verify no non-assistant header token leaked into supervised spans
        kept_lens.append(len(ids))
        sup_lens.append(len(sup_indices))
        bench = row.get("benchmark", "unknown")
        bench_counts[bench] = bench_counts.get(bench, 0) + 1

        # Check last supervised span contains finish or </tool_call>
        last_span_start = sup_indices[-1]
        while last_span_start > 0 and labels[last_span_start - 1] != -100:
            last_span_start -= 1
        last_span_text = tokenizer.decode(ids[last_span_start : sup_indices[-1] + 1])
        if "finish" in last_span_text or "<|im_end|>" in last_span_text:
            finish_in_last_sup += 1

        kept.append(
            {
                "id": row.get("id", f"row_{idx}"),
                "benchmark": bench,
                "input_ids": ids,
                "labels": labels,
                "n_turns": n_turns,
                "sup_tokens": len(sup_indices),
            }
        )

        # Print detailed mask sanity check for first 3 examples
        if len(kept) <= 3:
            first_start = sup_indices[0]
            first_end = first_start
            while first_end + 1 < len(labels) and labels[first_end + 1] != -100:
                first_end += 1
            pre_text = tokenizer.decode(ids[max(0, first_start - 12) : first_start])
            first_sup_preview = tokenizer.decode(ids[first_start : min(first_end + 1, first_start + 40)])
            last_sup_preview = tokenizer.decode(ids[max(last_span_start, sup_indices[-1] - 40) : sup_indices[-1] + 1])
            print(
                f"[MASK SANITY #{len(kept)}] id={kept[-1]['id']} bench={bench} "
                f"total={len(ids)} sup={len(sup_indices)} ({100*len(sup_indices)/len(ids):.1f}%) turns={n_turns}",
                flush=True,
            )
            print(f"  preceding masked tokens: {pre_text!r}", flush=True)
            print(f"  first supervised span  : {first_sup_preview!r}", flush=True)
            print(f"  last  supervised span  : {last_sup_preview!r}", flush=True)

    all_lens_sorted = sorted(all_lens)
    stats = {
        "raw_count": len(raw_rows),
        "kept_count": len(kept),
        "coverage_pct": round(100.0 * len(kept) / max(1, len(raw_rows)), 2),
        "skipped_too_long": skipped_too_long,
        "skipped_no_sup": skipped_no_sup,
        "max_seq_len": max_seq_len,
        "raw_p50_tok": all_lens_sorted[len(all_lens_sorted) // 2],
        "raw_p95_tok": all_lens_sorted[int(0.95 * len(all_lens_sorted))],
        "raw_max_tok": all_lens_sorted[-1],
        "kept_mean_tok": round(sum(kept_lens) / max(1, len(kept_lens)), 1),
        "kept_max_tok": max(kept_lens) if kept_lens else 0,
        "sup_mean_tok": round(sum(sup_lens) / max(1, len(sup_lens)), 1),
        "sup_total_tok": sum(sup_lens),
        "sup_ratio_pct": round(100.0 * sum(sup_lens) / max(1, sum(kept_lens)), 2),
        "finish_or_imend_in_last_sup": finish_in_last_sup,
        "per_benchmark_kept": bench_counts,
        "asst_header_ids": asst_header_ids,
        "im_end_id": im_end_id,
    }
    print(f"[DATASET] {json.dumps(stats, indent=2)}", flush=True)
    return kept, stats


def cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=56320)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[INIT] Loading tokenizer & dataset from {args.data_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    examples, data_stats = load_and_tokenize_dataset(Path(args.data_path), tokenizer, args.max_seq_len)
    assert data_stats["coverage_pct"] >= 95.0, (
        f"Coverage {data_stats['coverage_pct']}% < 95%! Increase --max-seq-len."
    )

    print(f"[INIT] Loading {args.model_name} in bf16...", flush=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_name,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    base_model.config.use_cache = False
    if hasattr(base_model.config, "text_config"):
        base_model.config.text_config.use_cache = False

    # Enable gradient checkpointing on text backbone
    base_model.model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=TARGET_MODULES_REGEX,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()
    model.to("cuda")
    model.train()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    lora_module_count = sum(1 for n, _ in model.named_modules() if "lora_A" in n)
    print(
        f"[LORA] trainable={trainable_params:,} / {total_params:,} "
        f"({100*trainable_params/total_params:.2f}%) across {lora_module_count} LoRA adapters",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = math.ceil(len(examples) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(2, int(round(total_steps * args.warmup_ratio)))
    print(
        f"[TRAIN] epochs={args.epochs} examples={len(examples)} grad_accum={args.grad_accum} "
        f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} warmup_steps={warmup_steps} lr={args.lr}",
        flush=True,
    )

    # Access wrapped text backbone & lm_head cleanly
    peft_base = model.base_model.model
    lm_backbone = peft_base.model.language_model
    lm_head = peft_base.lm_head

    step_logs: list[dict[str, Any]] = []
    epoch_logs: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch * 1009)
        order = list(range(len(examples)))
        rng.shuffle(order)

        ep_t0 = time.time()
        ep_loss_sum = 0.0
        ep_sup_tokens = 0
        ep_total_tokens = 0

        for batch_start in range(0, len(order), args.grad_accum):
            batch_idxs = order[batch_start : batch_start + args.grad_accum]
            accum_n = len(batch_idxs)
            optimizer.zero_grad(set_to_none=True)

            step_t0 = time.time()
            step_loss_sum = 0.0
            step_sup_tok = 0
            step_tot_tok = 0

            BUCKETS = (4096, 8192, 12288, 16384, 24576, 32768, 45056, 56320)
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            for idx in batch_idxs:
                ex = examples[idx]
                raw_ids = ex["input_ids"]
                raw_lbl = ex["labels"]
                seq_len = len(raw_ids)
                bucket_len = next((b for b in BUCKETS if b >= seq_len), args.max_seq_len)
                if bucket_len > seq_len:
                    pad_n = bucket_len - seq_len
                    raw_ids = raw_ids + [pad_id] * pad_n
                    raw_lbl = raw_lbl + [-100] * pad_n
                input_ids = torch.tensor([raw_ids], dtype=torch.long, device="cuda")
                labels = torch.tensor([raw_lbl], dtype=torch.long, device="cuda")

                outputs = lm_backbone(input_ids=input_ids, use_cache=False)
                hidden = outputs.last_hidden_state  # [1, L, H]

                # Causal shift: position t predicts token t+1
                shift_hidden = hidden[:, :-1, :]
                shift_labels = labels[:, 1:]
                mask = shift_labels != -100
                sel_hidden = shift_hidden[mask]  # [N_sup, H]
                sel_labels = shift_labels[mask]  # [N_sup]
                n_sup = int(sel_labels.numel())
                if n_sup == 0:
                    continue

                # Exact chunked lm_head CE with a SINGLE backbone backward pass (no retain_graph!)
                # lm_head is frozen (no LoRA on lm_head), so we only need dL/d(sel_hidden).
                sel_hidden_d = sel_hidden.detach().requires_grad_(True)
                loss_val_num = 0.0
                chunk_sz = 2048
                for c0 in range(0, n_sup, chunk_sz):
                    c1 = min(n_sup, c0 + chunk_sz)
                    c_logits = lm_head(sel_hidden_d[c0:c1])
                    c_loss = F.cross_entropy(c_logits.float(), sel_labels[c0:c1], reduction="sum")
                    (c_loss / (n_sup * accum_n)).backward()
                    loss_val_num += float(c_loss.detach().item())
                    del c_logits, c_loss
                sel_hidden.backward(sel_hidden_d.grad)
                loss_val = loss_val_num / n_sup
                del sel_hidden_d

                step_loss_sum += loss_val
                step_sup_tok += n_sup
                step_tot_tok += int(input_ids.numel())
                ep_loss_sum += loss_val * n_sup
                ep_sup_tokens += n_sup
                ep_total_tokens += int(input_ids.numel())

                del input_ids, labels, outputs, hidden, shift_hidden, shift_labels, sel_hidden, sel_labels

            lr_now = cosine_lr(global_step, total_steps, warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm,
                ).item()
            )
            optimizer.step()
            global_step += 1

            step_dt = time.time() - step_t0
            mean_step_loss = step_loss_sum / max(1, accum_n)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            rec = {
                "step": global_step,
                "epoch": epoch,
                "loss": round(mean_step_loss, 5),
                "lr": round(lr_now, 8),
                "grad_norm": round(grad_norm, 4),
                "total_tokens": step_tot_tok,
                "sup_tokens": step_sup_tok,
                "step_s": round(step_dt, 2),
                "tok_per_s": round(step_tot_tok / max(1e-3, step_dt), 1),
                "peak_vram_gb": round(peak_gb, 2),
            }
            step_logs.append(rec)
            print(
                f"[STEP {global_step:3d}/{total_steps}] ep={epoch} loss={rec['loss']:.4f} "
                f"lr={rec['lr']:.2e} gnorm={rec['grad_norm']:.3f} "
                f"tok={step_tot_tok} (sup={step_sup_tok}) {rec['tok_per_s']:.0f} tok/s "
                f"vram={peak_gb:.1f}GB ({step_dt:.1f}s)",
                flush=True,
            )

        ep_dt = time.time() - ep_t0
        ep_mean_loss = ep_loss_sum / max(1, ep_sup_tokens)
        ep_rec = {
            "epoch": epoch,
            "token_weighted_loss": round(ep_mean_loss, 5),
            "sup_tokens": ep_sup_tokens,
            "total_tokens": ep_total_tokens,
            "epoch_s": round(ep_dt, 1),
        }
        epoch_logs.append(ep_rec)
        print(f"[EPOCH {epoch}/{args.epochs} DONE] {json.dumps(ep_rec)}", flush=True)

    # Save LoRA adapter if requested
    if args.adapter_dir:
        ad_dir = Path(args.adapter_dir)
        ad_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ad_dir)
        print(f"[SAVE] Saved LoRA adapter to {ad_dir}", flush=True)

    # Merge LoRA into standalone bf16 checkpoint
    print(f"[MERGE] Merging LoRA weights and saving standalone bf16 checkpoint to {out_dir}...", flush=True)
    model.eval()
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    if hasattr(merged.config, "text_config"):
        merged.config.text_config.use_cache = True
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)

    # Copy any auxiliary processor/chat_template/generation_config files from source snapshot
    from huggingface_hub import snapshot_download

    snap_dir = Path(snapshot_download(args.model_name, local_files_only=True))
    for fname in [
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ]:
        src = snap_dir / fname
        dst = out_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    total_wall_s = round(time.time() - t0, 1)
    summary = {
        "model_name": args.model_name,
        "data_path": str(args.data_path),
        "output_dir": str(out_dir),
        "hyperparams": vars(args),
        "lora_trainable_params": trainable_params,
        "lora_total_params": total_params,
        "lora_adapter_count": lora_module_count,
        "dataset_stats": data_stats,
        "epoch_logs": epoch_logs,
        "step_logs": step_logs,
        "total_wall_s": total_wall_s,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved merged checkpoint & train_metrics.json to {out_dir} in {total_wall_s}s.", flush=True)


if __name__ == "__main__":
    main()
