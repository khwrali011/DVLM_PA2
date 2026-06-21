
# c2_sft_warmup.py — Day 3 / Task C2: SFT Warm-Up
"""
Task C2 — SFT Warm-Up

Implements:
- CausalLM SFT on chosen responses using SmolLM2-360M
- Prompt masking: labels[prompt_tokens] = -100
- Batch size 2 + grad_accum 16 by default, effective batch about 32
- Logs loss + perplexity every 100 optimizer steps by default
- Generates 5 greedy samples for sanity checking
- Saves two checkpoints:
    1) pi_ref: frozen base/reference policy checkpoint with no LoRA adapter
    2) pi_theta_0: trained LoRA adapter checkpoint after SFT warm-up

Run examples:
    python c2_sft_warmup.py
    python c2_sft_warmup.py --train_subset 6000 --batch_size 2 --grad_accum_steps 16
    python c2_sft_warmup.py --train_subset 100 --eval_prompts 5   # smoke test

Windows note:
    data_pipeline is imported before torch to avoid the torch + pyarrow
    import-order access violation observed in C0/C1 on this environment.
"""

# IMPORTANT: keep this before torch on the user's Windows setup.
from data_pipeline import load_and_parse_hh_rlhf

import argparse
import gc
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

import config

DEFAULT_TRAIN_SUBSET = int(getattr(config, "C2_TRAIN_SUBSET_SIZE", 6000))
DEFAULT_BATCH_SIZE = int(getattr(config, "C2_BATCH_SIZE", getattr(config, "SFT_BATCH_SIZE", 2)))
DEFAULT_GRAD_ACCUM = int(getattr(config, "C2_GRAD_ACCUM_STEPS", getattr(config, "GRAD_ACCUM_STEPS", 16)))
DEFAULT_EPOCHS = int(getattr(config, "C2_EPOCHS", 1))
DEFAULT_LR = float(getattr(config, "C2_LR", 2e-4))
DEFAULT_MAX_SEQ_LEN = int(getattr(config, "MAX_SEQ_LEN", 512))
DEFAULT_MAX_PROMPT_LEN = int(getattr(config, "MAX_PROMPT_LEN", 384))
DEFAULT_LOG_EVERY = int(getattr(config, "C2_LOG_EVERY", 100))
DEFAULT_OUTPUT_DIR = str(getattr(config, "C2_OUTPUT_DIR", "checkpoints/c2_sft_warmup"))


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


def safe_perplexity(loss_value: float) -> float:
    if loss_value > 20:
        return float("inf")
    return float(math.exp(loss_value))


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_trainable_summary(model: torch.nn.Module) -> None:
    total, trainable = count_parameters(model)
    print("\n" + "=" * 80)
    print("Trainable parameter summary")
    print("=" * 80)
    print(f"Total params    : {total:,}")
    print(f"Trainable params: {trainable:,} ({100.0 * trainable / total:.4f}%)")
    bad = [name for name, p in model.named_parameters() if p.requires_grad and "lora_" not in name.lower()]
    if bad:
        print("[WARNING] Non-LoRA trainable tensors found:")
        for name in bad[:20]:
            print("  -", name)
    else:
        print("[OK] Only LoRA parameters are trainable.")


class SFTChosenDataset(Dataset):
    """SFT dataset over HH-RLHF chosen responses."""
    def __init__(self, triples):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        t = self.triples[idx]
        return {"prompt": t.prompt, "response": t.chosen}


class SFTCollator:
    """Build CausalLM inputs and labels with prompt masking."""
    def __init__(self, tokenizer, max_seq_len: int, max_prompt_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.max_prompt_len = max_prompt_len

    def __call__(self, batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        input_ids_list, attention_mask_list, labels_list = [], [], []
        prompt_lens, response_lens = [], []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        for item in batch:
            prompt = item["prompt"].rstrip()
            response = item["response"].strip()
            prompt_ids = self.tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_prompt_len,
            )["input_ids"]
            max_response_len = max(1, self.max_seq_len - len(prompt_ids) - 1)
            response_ids = self.tokenizer(
                " " + response,
                add_special_tokens=False,
                truncation=True,
                max_length=max_response_len,
            )["input_ids"]
            if eos_id is not None:
                response_ids = response_ids + [eos_id]

            ids = (prompt_ids + response_ids)[: self.max_seq_len]
            labels = ids.copy()
            prompt_len = min(len(prompt_ids), len(ids))
            labels[:prompt_len] = [-100] * prompt_len
            if all(x == -100 for x in labels):
                labels[-1] = ids[-1]
            attn = [1] * len(ids)

            input_ids_list.append(torch.tensor(ids, dtype=torch.long))
            attention_mask_list.append(torch.tensor(attn, dtype=torch.long))
            labels_list.append(torch.tensor(labels, dtype=torch.long))
            prompt_lens.append(prompt_len)
            response_lens.append(max(0, len(ids) - prompt_len))

        max_len = max(x.size(0) for x in input_ids_list)
        padded_input_ids, padded_attention, padded_labels = [], [], []
        for ids, attn, labels in zip(input_ids_list, attention_mask_list, labels_list):
            pad_len = max_len - ids.size(0)
            if pad_len > 0:
                ids = torch.cat([ids, torch.full((pad_len,), pad_id, dtype=torch.long)])
                attn = torch.cat([attn, torch.zeros(pad_len, dtype=torch.long)])
                labels = torch.cat([labels, torch.full((pad_len,), -100, dtype=torch.long)])
            padded_input_ids.append(ids)
            padded_attention.append(attn)
            padded_labels.append(labels)

        return {
            "input_ids": torch.stack(padded_input_ids, dim=0),
            "attention_mask": torch.stack(padded_attention, dim=0),
            "labels": torch.stack(padded_labels, dim=0),
            "prompt_lens": torch.tensor(prompt_lens, dtype=torch.long),
            "response_lens": torch.tensor(response_lens, dtype=torch.long),
        }


def load_policy_model_and_tokenizer_for_sft():
    print("\n" + "#" * 80)
    print("# C2 — Loading SmolLM2 policy model")
    print("#" * 80)
    print("POLICY_MODEL_NAME:", config.POLICY_MODEL_NAME)
    is_local = os.path.isdir(str(config.POLICY_MODEL_NAME))

    tokenizer = AutoTokenizer.from_pretrained(config.POLICY_MODEL_NAME, local_files_only=is_local)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        config.POLICY_MODEL_NAME,
        torch_dtype=getattr(config, "DTYPE", torch.bfloat16),
        local_files_only=is_local,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if torch.cuda.is_available():
        model = model.to("cuda")
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model, tokenizer


def apply_lora_for_sft(model):
    lora_cfg = LoraConfig(
        r=getattr(config, "LORA_R", 8),
        lora_alpha=getattr(config, "LORA_ALPHA", 16),
        lora_dropout=getattr(config, "LORA_DROPOUT", 0.05),
        target_modules=getattr(config, "LORA_TARGET_MODULES", ["q_proj", "v_proj"]),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    print_trainable_summary(model)
    return model


@torch.no_grad()
def generate_greedy_samples(model, tokenizer, prompts: List[str], device: torch.device, max_new_tokens: int, max_prompt_len: int) -> List[Dict[str, str]]:
    model.eval()
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    old_use_cache = model.config.use_cache
    model.config.use_cache = True
    outputs = []
    for prompt in prompts:
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_prompt_len, padding=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        prompt_len = enc["input_ids"].shape[1]
        new_tokens = gen_ids[0, prompt_len:]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        outputs.append({"prompt": prompt, "completion": completion})
    tokenizer.padding_side = old_padding_side
    model.config.use_cache = old_use_cache
    return outputs


def save_pi_theta_checkpoint(model, tokenizer, output_dir: Path, train_metrics: Dict, args) -> Path:
    pi_theta_dir = output_dir / "pi_theta_0"
    pi_theta_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.save_pretrained(str(pi_theta_dir))
    tokenizer.save_pretrained(str(pi_theta_dir))
    manifest = {
        "checkpoint_type": "pi_theta_0_sft_lora_policy",
        "base_policy_model": str(config.POLICY_MODEL_NAME),
        "description": "Trainable SFT warm-up policy LoRA adapter. Load on top of base policy with PeftModel.from_pretrained.",
        "args": vars(args),
        "train_metrics": train_metrics,
    }
    with open(pi_theta_dir / "pi_theta_0_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Saved π_theta^(0) LoRA checkpoint to: {pi_theta_dir}")
    return pi_theta_dir


def save_loading_examples(output_dir: Path) -> None:
    example = f"""# load_c2_policies_example.py
# Example loading code for C2 checkpoints.

import os
os.environ[\"HF_HUB_OFFLINE\"] = \"1\"
os.environ[\"TRANSFORMERS_OFFLINE\"] = \"1\"

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

pi_ref_dir = r\"{str(output_dir / 'pi_ref')}\"
pi_theta_dir = r\"{str(output_dir / 'pi_theta_0')}\"
base_dir = r\"{str(config.POLICY_MODEL_NAME)}\"

ref_tokenizer = AutoTokenizer.from_pretrained(pi_ref_dir, local_files_only=True)
pi_ref = AutoModelForCausalLM.from_pretrained(pi_ref_dir, torch_dtype=torch.bfloat16, local_files_only=True)
pi_ref.eval()
for p in pi_ref.parameters():
    p.requires_grad_(False)

theta_tokenizer = AutoTokenizer.from_pretrained(pi_theta_dir, local_files_only=True)
base_policy = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, local_files_only=True)
pi_theta_0 = PeftModel.from_pretrained(base_policy, pi_theta_dir, local_files_only=True)
pi_theta_0.eval()

# Adapter-disabled reference behavior from the PEFT policy:
# with pi_theta_0.disable_adapter():
#     ref_outputs = pi_theta_0(input_ids=..., attention_mask=...)

print(\"Loaded pi_ref:\", pi_ref_dir)
print(\"Loaded pi_theta_0:\", pi_theta_dir)
"""
    path = output_dir / "load_c2_policies_example.py"
    path.write_text(example, encoding="utf-8")
    print(f"[OK] Saved loading example: {path}")


def save_pi_ref(output_dir: Path, tokenizer, skip_full: bool) -> Path:
    pi_ref_dir = output_dir / "pi_ref"
    if pi_ref_dir.exists():
        shutil.rmtree(pi_ref_dir)
    pi_ref_dir.mkdir(parents=True, exist_ok=True)

    if skip_full:
        tokenizer.save_pretrained(str(pi_ref_dir))
        manifest_type = "pi_ref_manifest_only"
        description = "Reference is base policy with adapters disabled; full model copy skipped."
    elif os.path.isdir(str(config.POLICY_MODEL_NAME)):
        print("\nSaving π_ref by copying local base policy folder...")
        shutil.rmtree(pi_ref_dir)
        shutil.copytree(str(config.POLICY_MODEL_NAME), str(pi_ref_dir))
        tokenizer.save_pretrained(str(pi_ref_dir))
        manifest_type = "pi_ref_frozen_base_policy"
        description = "Frozen reference policy. Equivalent to PEFT policy with adapters disabled."
    else:
        print("\nSaving π_ref by downloading/saving base policy checkpoint...")
        is_local = os.path.isdir(str(config.POLICY_MODEL_NAME))
        ref_model = AutoModelForCausalLM.from_pretrained(
            config.POLICY_MODEL_NAME,
            torch_dtype=getattr(config, "DTYPE", torch.bfloat16),
            local_files_only=is_local,
        )
        ref_model.config.pad_token_id = tokenizer.pad_token_id
        ref_model.config.use_cache = True
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model.save_pretrained(str(pi_ref_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(pi_ref_dir))
        del ref_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        manifest_type = "pi_ref_frozen_base_policy"
        description = "Frozen reference policy. Equivalent to PEFT policy with adapters disabled."

    with open(pi_ref_dir / "pi_ref_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "checkpoint_type": manifest_type,
            "base_policy_model": str(config.POLICY_MODEL_NAME),
            "description": description,
            "trainable": False,
        }, f, indent=2)
    print(f"[OK] Saved π_ref checkpoint to: {pi_ref_dir}")
    return pi_ref_dir


def train_sft_one_epoch(model, train_loader, optimizer, scheduler, device, grad_accum_steps: int, log_every: int) -> Dict[str, object]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    optimizer_step = 0
    running_losses = []
    logged = []

    pbar = tqdm(train_loader, desc="Training C2 SFT", dynamic_ncols=True)
    for batch in pbar:
        global_step += 1
        batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )
        loss = outputs.loss
        (loss / grad_accum_steps).backward()
        running_losses.append(float(loss.detach().cpu()))

        if global_step % grad_accum_steps == 0 or global_step == len(train_loader):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            recent_loss = float(np.mean(running_losses[-log_every:]))
            recent_ppl = safe_perplexity(recent_loss)
            pbar.set_postfix({"loss": f"{recent_loss:.4f}", "ppl": f"{recent_ppl:.2f}", "opt_step": optimizer_step})
            if optimizer_step % log_every == 0 or optimizer_step == 1:
                record = {
                    "optimizer_step": optimizer_step,
                    "global_batch_step": global_step,
                    "loss": recent_loss,
                    "perplexity": recent_ppl,
                    "lr": float(scheduler.get_last_lr()[0]),
                }
                logged.append(record)
                print(f"[C2 log] step={optimizer_step} loss={recent_loss:.4f} ppl={recent_ppl:.2f} lr={record['lr']:.3e}")

    final_loss = float(np.mean(running_losses)) if running_losses else float("nan")
    return {
        "train_loss": final_loss,
        "train_perplexity": safe_perplexity(final_loss),
        "num_batch_steps": global_step,
        "num_optimizer_steps": optimizer_step,
        "logs": logged,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Task C2 — SFT Warm-Up")
    parser.add_argument("--train_subset", type=int, default=DEFAULT_TRAIN_SUBSET)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad_accum_steps", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--max_seq_len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--max_prompt_len", type=int, default=DEFAULT_MAX_PROMPT_LEN)
    parser.add_argument("--log_every", type=int, default=DEFAULT_LOG_EVERY, help="Log every N optimizer steps")
    parser.add_argument("--eval_prompts", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=int(getattr(config, "SEED", 42)))
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--skip_full_pi_ref_save", action="store_true", help="Save only pi_ref manifest/tokenizer instead of full base model copy")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "#" * 80)
    print("# TASK C2 — SFT Warm-Up")
    print("#" * 80)
    print("Device:", device)
    print("Train subset:", args.train_subset)
    print("Batch size:", args.batch_size)
    print("Grad accumulation:", args.grad_accum_steps)
    print("Effective batch:", args.batch_size * args.grad_accum_steps)
    print("Epochs:", args.epochs)
    print("LR:", args.lr)
    print("Max seq len:", args.max_seq_len)
    print("Max prompt len:", args.max_prompt_len)
    print("Log every optimizer steps:", args.log_every)
    print("Output dir:", output_dir)

    print("\nLoading HH-RLHF train triples for chosen-response SFT...")
    train_triples = load_and_parse_hh_rlhf(split="train", max_examples=args.train_subset)

    base_model, tokenizer = load_policy_model_and_tokenizer_for_sft()
    save_pi_ref(output_dir, tokenizer, skip_full=args.skip_full_pi_ref_save)

    model = apply_lora_for_sft(base_model)
    print_gpu_memory("After policy + LoRA load: ")

    collator = SFTCollator(tokenizer, max_seq_len=args.max_seq_len, max_prompt_len=args.max_prompt_len)
    train_loader = DataLoader(
        SFTChosenDataset(train_triples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    update_steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_training_steps = max(1, update_steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.03 * total_training_steps))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_training_steps)

    print("\nTraining setup:")
    print("Batches per epoch:", len(train_loader))
    print("Optimizer steps:", total_training_steps)
    print("Warmup steps:", warmup_steps)

    all_train_metrics = []
    for epoch in range(1, args.epochs + 1):
        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 80)
        metrics = train_sft_one_epoch(model, train_loader, optimizer, scheduler, device, args.grad_accum_steps, args.log_every)
        metrics["epoch"] = epoch
        all_train_metrics.append(metrics)
        print("Epoch metrics:", json.dumps({k: v for k, v in metrics.items() if k != "logs"}, indent=2))
        print_gpu_memory("After epoch: ")

    print("\n" + "#" * 80)
    print("# Greedy sample generation sanity check")
    print("#" * 80)
    sample_prompts = [t.prompt for t in train_triples[: args.eval_prompts]]
    samples = generate_greedy_samples(model, tokenizer, sample_prompts, device, args.max_new_tokens, args.max_prompt_len)
    for i, s in enumerate(samples, start=1):
        print("\n" + "-" * 80)
        print(f"Sample {i}")
        print("PROMPT tail:")
        print(s["prompt"][-500:])
        print("\nCOMPLETION:")
        print(s["completion"])

    final_metrics = all_train_metrics[-1] if all_train_metrics else {}
    pi_theta_dir = save_pi_theta_checkpoint(model, tokenizer, output_dir, final_metrics, args)

    summary = {
        "args": vars(args),
        "base_policy_model": str(config.POLICY_MODEL_NAME),
        "pi_ref_dir": str(output_dir / "pi_ref"),
        "pi_theta_0_dir": str(pi_theta_dir),
        "train_metrics_by_epoch": all_train_metrics,
        "greedy_samples": samples,
    }
    with open(output_dir / "c2_sft_metrics_and_samples.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_loading_examples(output_dir)

    print("\n" + "#" * 80)
    print("# TASK C2 COMPLETE")
    print("#" * 80)
    print(f"π_ref saved at      : {output_dir / 'pi_ref'}")
    print(f"π_theta^(0) saved at: {pi_theta_dir}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
