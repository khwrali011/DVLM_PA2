
# c4_dpo_training.py — Day 4 / Task C4: Direct Preference Optimization
"""
Task C4 — DPO Implementation

Implements teacher-forced response-only sequence log-probs, DPO loss, frozen
reference policy, init sanity check, one-epoch DPO training, logging, evaluation,
and checkpoint saving.
"""

# Windows-safe import order: import datasets/pyarrow path before torch.
from data_pipeline import load_and_parse_hh_rlhf

import argparse
import gc
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

import config

DEFAULT_TRAIN_SUBSET = int(getattr(config, "C4_TRAIN_SUBSET_SIZE", 8000))
DEFAULT_EVAL_SUBSET = int(getattr(config, "C4_EVAL_SUBSET_SIZE", 500))
DEFAULT_BATCH_SIZE = int(getattr(config, "C4_BATCH_SIZE", 2))
DEFAULT_GRAD_ACCUM = int(getattr(config, "C4_GRAD_ACCUM_STEPS", getattr(config, "GRAD_ACCUM_STEPS", 16)))
DEFAULT_EPOCHS = int(getattr(config, "C4_EPOCHS", 1))
DEFAULT_LR = float(getattr(config, "C4_LR", 1e-5))
DEFAULT_BETA = float(getattr(config, "C4_BETA", 0.1))
DEFAULT_MAX_SEQ_LEN = int(getattr(config, "MAX_SEQ_LEN", 512))
DEFAULT_MAX_PROMPT_LEN = int(getattr(config, "MAX_PROMPT_LEN", 384))
DEFAULT_LOG_EVERY = int(getattr(config, "C4_LOG_EVERY", 25))
DEFAULT_OUTPUT_DIR = str(getattr(config, "C4_OUTPUT_DIR", "checkpoints/c4_dpo_aligned"))
DEFAULT_SFT_ADAPTER_DIR = str(getattr(config, "C2_PI_THETA_0_DIR", "checkpoints/c2_sft_warmup/pi_theta_0"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_gpu_memory(prefix: str = "") -> None:
    if not torch.cuda.is_available():
        print(f"{prefix}CUDA not available; running on CPU.")
        return
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"{prefix}GPU memory allocated={allocated:.1f} MB | reserved={reserved:.1f} MB | peak={peak:.1f} MB")


def count_parameters(model) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_trainable_summary(model, name: str) -> None:
    total, trainable = count_parameters(model)
    print("\n" + "=" * 80)
    print(f"Trainable parameter summary — {name}")
    print("=" * 80)
    print(f"Total params    : {total:,}")
    print(f"Trainable params: {trainable:,} ({100.0 * trainable / total:.4f}%)")
    bad = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n.lower()]
    if bad:
        print("[WARNING] Non-LoRA trainable tensors found:")
        for n in bad[:20]:
            print("  -", n)
    else:
        print("[OK] Only LoRA parameters are trainable." if trainable > 0 else "[OK] Model is fully frozen.")


def resolve_path(path_like: str) -> str:
    p = Path(path_like)
    if p.exists():
        return str(p)
    alt = Path.cwd() / path_like
    if alt.exists():
        return str(alt)
    return path_like


class DPOPreferenceDataset(Dataset):
    def __init__(self, triples):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        t = self.triples[idx]
        return {"prompt": t.prompt, "chosen": t.chosen, "rejected": t.rejected}


class DPOCollator:
    def __init__(self, tokenizer, max_seq_len: int, max_prompt_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.max_prompt_len = max_prompt_len

    def encode_side(self, prompt: str, response: str) -> Tuple[List[int], List[int], List[int]]:
        prompt_ids = self.tokenizer(
            prompt.rstrip(),
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_prompt_len,
        )["input_ids"]
        max_response_len = max(1, self.max_seq_len - len(prompt_ids) - 1)
        response_ids = self.tokenizer(
            " " + response.strip(),
            add_special_tokens=False,
            truncation=True,
            max_length=max_response_len,
        )["input_ids"]
        if self.tokenizer.eos_token_id is not None:
            response_ids.append(self.tokenizer.eos_token_id)

        input_ids = (prompt_ids + response_ids)[: self.max_seq_len]
        prompt_len = min(len(prompt_ids), len(input_ids))
        attention_mask = [1] * len(input_ids)
        response_mask = [0] * prompt_len + [1] * max(0, len(input_ids) - prompt_len)
        response_mask = response_mask[: len(input_ids)]
        return input_ids, attention_mask, response_mask

    def pad_encoded(self, encoded_items: List[Tuple[List[int], List[int], List[int]]]) -> Dict[str, torch.Tensor]:
        pad_id = self.tokenizer.pad_token_id
        max_len = max(len(x[0]) for x in encoded_items)
        ids_all, attn_all, resp_all = [], [], []
        for ids, attn, resp in encoded_items:
            pad_len = max_len - len(ids)
            ids_all.append(torch.tensor(ids + [pad_id] * pad_len, dtype=torch.long))
            attn_all.append(torch.tensor(attn + [0] * pad_len, dtype=torch.long))
            resp_all.append(torch.tensor(resp + [0] * pad_len, dtype=torch.long))
        return {
            "input_ids": torch.stack(ids_all, dim=0),
            "attention_mask": torch.stack(attn_all, dim=0),
            "response_mask": torch.stack(resp_all, dim=0),
        }

    def __call__(self, batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        chosen = self.pad_encoded([self.encode_side(x["prompt"], x["chosen"]) for x in batch])
        rejected = self.pad_encoded([self.encode_side(x["prompt"], x["rejected"]) for x in batch])
        return {
            "chosen_input_ids": chosen["input_ids"],
            "chosen_attention_mask": chosen["attention_mask"],
            "chosen_response_mask": chosen["response_mask"],
            "rejected_input_ids": rejected["input_ids"],
            "rejected_attention_mask": rejected["attention_mask"],
            "rejected_response_mask": rejected["response_mask"],
        }


def load_tokenizer():
    is_local = os.path.isdir(str(config.POLICY_MODEL_NAME))
    tokenizer = AutoTokenizer.from_pretrained(config.POLICY_MODEL_NAME, local_files_only=is_local)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_policy():
    is_local = os.path.isdir(str(config.POLICY_MODEL_NAME))
    model = AutoModelForCausalLM.from_pretrained(
        config.POLICY_MODEL_NAME,
        torch_dtype=getattr(config, "DTYPE", torch.bfloat16),
        local_files_only=is_local,
    )
    model.config.pad_token_id = getattr(model.config, "pad_token_id", None) or 0
    model.config.use_cache = False
    return model


def load_policy_and_reference(sft_adapter_dir: str, device: torch.device):
    sft_adapter_dir = resolve_path(sft_adapter_dir)
    print("\n" + "#" * 80)
    print("# C4 — Loading policy and frozen reference")
    print("#" * 80)
    print("Base policy      :", config.POLICY_MODEL_NAME)
    print("SFT adapter/piθ0 :", sft_adapter_dir)

    if not Path(sft_adapter_dir).exists():
        raise FileNotFoundError(
            f"SFT adapter directory not found: {sft_adapter_dir}\n"
            "Expected C2 output, e.g. checkpoints/c2_sft_warmup/pi_theta_0"
        )

    # Trainable DPO policy starts from the C2 SFT adapter.
    policy_base = load_base_policy()
    policy = PeftModel.from_pretrained(policy_base, sft_adapter_dir, is_trainable=True, local_files_only=True)
    policy.config.use_cache = False
    if hasattr(policy, "gradient_checkpointing_enable"):
        policy.gradient_checkpointing_enable()
    if hasattr(policy, "enable_input_require_grads"):
        policy.enable_input_require_grads()
    policy.to(device)

    # Frozen reference is a separate frozen copy of initial SFT policy.
    # This makes z≈0 at init.
    ref_base = load_base_policy()
    ref_model = PeftModel.from_pretrained(ref_base, sft_adapter_dir, is_trainable=False, local_files_only=True)
    ref_model.config.use_cache = False
    ref_model.to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    print_trainable_summary(policy, "DPO policy πθ")
    print_trainable_summary(ref_model, "Frozen reference πref")
    print_gpu_memory("After policy/ref load: ")
    return policy, ref_model


def sequence_log_probs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    # Teacher-forced response-only sequence log-prob.
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits

    # Probability of token t is predicted by logits at t-1.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_response_mask = response_mask[:, 1:].contiguous().float()
    shift_attention_mask = attention_mask[:, 1:].contiguous().float()
    token_mask = shift_response_mask * shift_attention_mask

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return (token_log_probs * token_mask).sum(dim=-1)


def dpo_loss_from_logps(pi_c, pi_r, ref_c, ref_r, beta: float):
    pi_logratio = pi_c - pi_r
    ref_logratio = ref_c - ref_r
    raw_margin = pi_logratio - ref_logratio
    z = beta * raw_margin
    loss = -F.logsigmoid(z).mean()
    with torch.no_grad():
        logs = {
            "loss": float(loss.detach().cpu()),
            "z_mean": float(z.mean().detach().cpu()),
            "z_std": float(z.std(unbiased=False).detach().cpu()) if z.numel() > 1 else 0.0,
            "raw_margin_mean": float(raw_margin.mean().detach().cpu()),
            "pi_logratio_mean": float(pi_logratio.mean().detach().cpu()),
            "ref_logratio_mean": float(ref_logratio.mean().detach().cpu()),
            "pref_acc": float((z > 0).float().mean().item()),
            "tie_frac": float((z.abs() < 1e-6).float().mean().item()),
        }
    return loss, logs


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def compute_batch_dpo_loss(policy, ref_model, batch: Dict[str, torch.Tensor], beta: float):
    pi_c = sequence_log_probs(policy, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_response_mask"])
    pi_r = sequence_log_probs(policy, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_response_mask"])
    with torch.no_grad():
        ref_c = sequence_log_probs(ref_model, batch["chosen_input_ids"], batch["chosen_attention_mask"], batch["chosen_response_mask"])
        ref_r = sequence_log_probs(ref_model, batch["rejected_input_ids"], batch["rejected_attention_mask"], batch["rejected_response_mask"])
    return dpo_loss_from_logps(pi_c, pi_r, ref_c, ref_r, beta)


@torch.no_grad()
def sanity_check_init(policy, ref_model, loader, device: torch.device, beta: float, num_batches: int = 8):
    policy.eval()
    ref_model.eval()
    logs_all = []
    for i, batch in enumerate(loader):
        if i >= num_batches:
            break
        batch = move_batch_to_device(batch, device)
        _, logs = compute_batch_dpo_loss(policy, ref_model, batch, beta)
        logs_all.append(logs)
    if not logs_all:
        return {}
    summary = {k: float(np.mean([x[k] for x in logs_all])) for k in logs_all[0].keys()}
    print("\n" + "#" * 80)
    print("# DPO init sanity check")
    print("#" * 80)
    print(json.dumps(summary, indent=2))
    print("Expected: z_mean≈0. If z is exactly tied, pref_acc using z>0 may print 0.0;")
    print("exact ties correspond conceptually to about 50% random preference accuracy.")
    return summary


def train_dpo_one_epoch(policy, ref_model, loader, optimizer, scheduler, device, beta, grad_accum_steps, log_every):
    policy.train()
    ref_model.eval()
    optimizer.zero_grad(set_to_none=True)
    batch_step = 0
    opt_step = 0
    keys = ["loss", "z_mean", "z_std", "raw_margin_mean", "pi_logratio_mean", "ref_logratio_mean", "pref_acc", "tie_frac"]
    running = {k: [] for k in keys}
    logs_by_step = []
    acc_at_or_after_100 = None

    pbar = tqdm(loader, desc="Training C4 DPO", dynamic_ncols=True)
    for batch in pbar:
        batch_step += 1
        batch = move_batch_to_device(batch, device)
        loss, logs = compute_batch_dpo_loss(policy, ref_model, batch, beta)
        (loss / grad_accum_steps).backward()
        for k in keys:
            running[k].append(logs[k])

        if batch_step % grad_accum_steps == 0 or batch_step == len(loader):
            torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            recent = {k: float(np.mean(v[-log_every:])) for k, v in running.items()}
            pbar.set_postfix({"loss": f"{recent['loss']:.4f}", "z": f"{recent['z_mean']:.3f}", "acc": f"{recent['pref_acc']:.3f}", "opt": opt_step})

            if opt_step % log_every == 0 or opt_step == 1:
                record = {"optimizer_step": opt_step, "batch_step": batch_step, "lr": float(scheduler.get_last_lr()[0]), **recent}
                logs_by_step.append(record)
                print(f"[C4 log] step={opt_step} loss={record['loss']:.4f} z={record['z_mean']:.4f} acc={record['pref_acc']:.3f} lr={record['lr']:.3e}")

            if opt_step >= 100 and acc_at_or_after_100 is None:
                acc_at_or_after_100 = recent["pref_acc"]
                if acc_at_or_after_100 > 0.55:
                    print(f"[OK] Preference accuracy >55% by step {opt_step}: {acc_at_or_after_100:.3f}")
                else:
                    print(f"[WARNING] Preference accuracy not >55% by step {opt_step}: {acc_at_or_after_100:.3f}")

    final = {k: float(np.mean(v)) if v else float("nan") for k, v in running.items()}
    final["num_batch_steps"] = batch_step
    final["num_optimizer_steps"] = opt_step
    final["acc_at_or_after_100"] = acc_at_or_after_100
    final["logs_by_step"] = logs_by_step
    return final


@torch.no_grad()
def evaluate_dpo(policy, ref_model, loader, device, beta):
    policy.eval()
    ref_model.eval()
    logs_all = []
    for batch in tqdm(loader, desc="Evaluating C4 DPO", dynamic_ncols=True):
        batch = move_batch_to_device(batch, device)
        _, logs = compute_batch_dpo_loss(policy, ref_model, batch, beta)
        logs_all.append(logs)
    if not logs_all:
        return {}
    return {k: float(np.mean([x[k] for x in logs_all])) for k in logs_all[0].keys()}


def save_dpo_checkpoint(policy, tokenizer, output_dir: Path, args, sanity_metrics, train_metrics, eval_metrics) -> Path:
    ckpt_dir = output_dir / "pi_dpo_aligned"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.eval()
    policy.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    manifest = {
        "checkpoint_type": "dpo_aligned_lora_policy",
        "base_policy_model": str(config.POLICY_MODEL_NAME),
        "sft_adapter_dir": str(args.sft_adapter_dir),
        "beta": args.beta,
        "args": vars(args),
        "sanity_metrics": sanity_metrics,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "load_note": "Load base SmolLM2 model, then PeftModel.from_pretrained(base, this checkpoint).",
    }
    with open(ckpt_dir / "c4_dpo_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Saved DPO-aligned checkpoint to: {ckpt_dir}")
    return ckpt_dir


def save_loading_example(output_dir: Path, ckpt_dir: Path) -> None:
    lines = [
        "# load_c4_dpo_policy_example.py",
        "# Example: load the C4 DPO-aligned policy.",
        "",
        "import os",
        "os.environ['HF_HUB_OFFLINE'] = '1'",
        "os.environ['TRANSFORMERS_OFFLINE'] = '1'",
        "",
        "import torch",
        "from peft import PeftModel",
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "import config",
        "",
        f"base_dir = r'{str(config.POLICY_MODEL_NAME)}'",
        f"dpo_adapter_dir = r'{str(ckpt_dir)}'",
        "",
        "tokenizer = AutoTokenizer.from_pretrained(dpo_adapter_dir, local_files_only=True)",
        "base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=config.DTYPE, local_files_only=True)",
        "model = PeftModel.from_pretrained(base, dpo_adapter_dir, local_files_only=True)",
        "model.eval()",
        "print('Loaded DPO policy:', dpo_adapter_dir)",
        "",
    ]
    path = output_dir / "load_c4_dpo_policy_example.py"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Saved loading example: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Task C4 — DPO Training")
    parser.add_argument("--train_subset", type=int, default=DEFAULT_TRAIN_SUBSET)
    parser.add_argument("--eval_subset", type=int, default=DEFAULT_EVAL_SUBSET)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad_accum_steps", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--max_seq_len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--max_prompt_len", type=int, default=DEFAULT_MAX_PROMPT_LEN)
    parser.add_argument("--log_every", type=int, default=DEFAULT_LOG_EVERY)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sft_adapter_dir", type=str, default=DEFAULT_SFT_ADAPTER_DIR)
    parser.add_argument("--seed", type=int, default=int(getattr(config, "SEED", 42)))
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--sanity_batches", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "#" * 80)
    print("# TASK C4 — DPO Implementation")
    print("#" * 80)
    print("Device:", device)
    print("Train subset:", args.train_subset)
    print("Eval subset:", args.eval_subset)
    print("Batch size:", args.batch_size)
    print("Grad accumulation:", args.grad_accum_steps)
    print("Effective batch:", args.batch_size * args.grad_accum_steps)
    print("Epochs:", args.epochs)
    print("LR:", args.lr)
    print("Beta:", args.beta)
    print("Max seq len:", args.max_seq_len)
    print("Max prompt len:", args.max_prompt_len)
    print("Log every optimizer steps:", args.log_every)
    print("SFT adapter dir:", args.sft_adapter_dir)
    print("Output dir:", output_dir)

    tokenizer = load_tokenizer()
    collator = DPOCollator(tokenizer, args.max_seq_len, args.max_prompt_len)

    print("\nLoading HH-RLHF triples for DPO...")
    train_triples = load_and_parse_hh_rlhf(split="train", max_examples=args.train_subset)
    eval_triples = load_and_parse_hh_rlhf(split="test", max_examples=args.eval_subset)

    train_loader = DataLoader(
        DPOPreferenceDataset(train_triples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    eval_loader = DataLoader(
        DPOPreferenceDataset(eval_triples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    policy, ref_model = load_policy_and_reference(args.sft_adapter_dir, device)
    sanity_metrics = sanity_check_init(policy, ref_model, train_loader, device, args.beta, args.sanity_batches)

    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    update_steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_training_steps = max(1, update_steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.03 * total_training_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_training_steps)

    print("\nTraining setup:")
    print("Batches per epoch:", len(train_loader))
    print("Optimizer steps:", total_training_steps)
    print("Warmup steps:", warmup_steps)

    train_metrics_by_epoch = []
    for epoch in range(1, args.epochs + 1):
        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 80)
        metrics = train_dpo_one_epoch(policy, ref_model, train_loader, optimizer, scheduler, device, args.beta, args.grad_accum_steps, args.log_every)
        metrics["epoch"] = epoch
        train_metrics_by_epoch.append(metrics)
        compact = {k: v for k, v in metrics.items() if k != "logs_by_step"}
        print("Epoch metrics:", json.dumps(compact, indent=2))
        print_gpu_memory("After epoch: ")

    print("\n" + "#" * 80)
    print("# Evaluation")
    print("#" * 80)
    eval_metrics = evaluate_dpo(policy, ref_model, eval_loader, device, args.beta)
    print("Eval metrics:", json.dumps(eval_metrics, indent=2))

    final_train_metrics = train_metrics_by_epoch[-1] if train_metrics_by_epoch else {}
    ckpt_dir = save_dpo_checkpoint(policy, tokenizer, output_dir, args, sanity_metrics, final_train_metrics, eval_metrics)
    save_loading_example(output_dir, ckpt_dir)

    summary = {
        "args": vars(args),
        "sanity_metrics": sanity_metrics,
        "train_metrics_by_epoch": train_metrics_by_epoch,
        "eval_metrics": eval_metrics,
        "checkpoint_dir": str(ckpt_dir),
    }
    with open(output_dir / "c4_dpo_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved metrics to: {output_dir / 'c4_dpo_metrics.json'}")

    print("\n" + "#" * 80)
    print("# TASK C4 COMPLETE")
    print("#" * 80)
    print(f"DPO-aligned checkpoint saved at: {ckpt_dir}")

    del policy
    del ref_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
