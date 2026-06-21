
# c1_train_reward_model.py — Day 2 / Task C1: Reward Model Training
# See header below for requirements implemented.
"""
Task C1 — Reward Model Training

Implements:
- Llama-3.2-1B AutoModelForSequenceClassification in 4-bit
- LoRA on backbone; train only LoRA + scalar score head
- Separate prompt+chosen / prompt+rejected tokenization with right padding
- Manual last-non-pad pooling for rewards
- Margin ranking loss + lambda_reg=1e-3 reward regularization
- One epoch on subset, held-out preference accuracy, reward histograms
- Frozen PEFT RM checkpoint saving
"""

# IMPORTANT: Import data_pipeline before torch on this Windows setup to avoid
# the torch + pyarrow import-order access violation seen during C0.
from data_pipeline import load_and_parse_hh_rlhf

import argparse
import gc
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)

import config


DEFAULT_TRAIN_SUBSET = int(getattr(config, "C1_TRAIN_SUBSET_SIZE", 6000))
DEFAULT_EVAL_SUBSET = int(getattr(config, "C1_EVAL_SUBSET_SIZE", 500))
DEFAULT_BATCH_SIZE = int(getattr(config, "C1_RM_BATCH_SIZE", 1))
DEFAULT_GRAD_ACCUM = int(getattr(config, "C1_GRAD_ACCUM_STEPS", 16))
DEFAULT_LR = float(getattr(config, "C1_LR", 2e-4))
DEFAULT_EPOCHS = int(getattr(config, "C1_EPOCHS", 1))
DEFAULT_MARGIN = float(getattr(config, "C1_MARGIN", 1.0))
DEFAULT_LAMBDA_REG = float(getattr(config, "C1_LAMBDA_REG", 1e-3))
DEFAULT_MAX_SEQ_LEN = int(getattr(config, "MAX_SEQ_LEN", 512))
DEFAULT_OUTPUT_DIR = str(getattr(config, "C1_OUTPUT_DIR", "checkpoints/c1_reward_model"))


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


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def freeze_non_lora_except_score(model: torch.nn.Module) -> None:
    """Defensively keep only LoRA parameters and score/classifier head trainable."""
    for name, param in model.named_parameters():
        lname = name.lower()
        param.requires_grad_("lora_" in lname or "score" in lname)


def print_trainable_summary(model: torch.nn.Module) -> None:
    total, trainable = count_parameters(model)
    print("\n" + "=" * 80)
    print("Trainable parameter summary")
    print("=" * 80)
    print(f"Total params    : {total:,}")
    print(f"Trainable params: {trainable:,} ({100.0 * trainable / total:.4f}%)")

    lora_params = score_params = other_params = 0
    unexpected = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if "lora_" in lname:
            lora_params += p.numel()
        elif "score" in lname:
            score_params += p.numel()
        else:
            other_params += p.numel()
            unexpected.append(name)

    print(f"LoRA trainable params : {lora_params:,}")
    print(f"Score trainable params: {score_params:,}")
    print(f"Other trainable params: {other_params:,}")
    if unexpected:
        print("[WARNING] Unexpected trainable tensors:")
        for name in unexpected[:20]:
            print("  -", name)
    else:
        print("[OK] Only LoRA + scalar score head are trainable.")


class RewardPairDataset(Dataset):
    """Raw preference pairs: prompt, chosen response, rejected response."""
    def __init__(self, triples):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        t = self.triples[idx]
        return {"prompt": t.prompt, "chosen": t.chosen, "rejected": t.rejected}


def collate_reward_pairs(batch: List[Dict[str, str]]) -> Dict[str, List[str]]:
    return {
        "prompt": [x["prompt"] for x in batch],
        "chosen": [x["chosen"] for x in batch],
        "rejected": [x["rejected"] for x in batch],
    }


def make_texts(prompts: List[str], responses: List[str]) -> List[str]:
    # HH prompt already ends with Assistant:. Add response after one space.
    return [p.rstrip() + " " + r.strip() for p, r in zip(prompts, responses)]


def tokenize_texts(tokenizer, texts: List[str], max_length: int, device: torch.device) -> Dict[str, torch.Tensor]:
    # Right padding for RM; last valid token is attention_mask.sum(1)-1.
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in enc.items()}


def load_tokenizer_and_reward_model():
    print("\n" + "#" * 80)
    print("# C1 — Loading RM backbone as AutoModelForSequenceClassification")
    print("#" * 80)
    print("RM_BACKBONE_NAME:", config.RM_BACKBONE_NAME)

    is_local = os.path.isdir(str(config.RM_BACKBONE_NAME))

    tokenizer = AutoTokenizer.from_pretrained(
        config.RM_BACKBONE_NAME,
        local_files_only=is_local,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    quant_config = None
    if bool(getattr(config, "USE_4BIT_RM_BACKBONE", True)):
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=getattr(config, "DTYPE", torch.bfloat16),
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        config.RM_BACKBONE_NAME,
        num_labels=1,
        quantization_config=quant_config,
        torch_dtype=getattr(config, "DTYPE", torch.bfloat16),
        device_map={"": 0} if torch.cuda.is_available() else None,
        local_files_only=is_local,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=getattr(config, "LORA_R", 8),
        lora_alpha=getattr(config, "LORA_ALPHA", 16),
        lora_dropout=getattr(config, "LORA_DROPOUT", 0.05),
        target_modules=getattr(config, "LORA_TARGET_MODULES", ["q_proj", "v_proj"]),
        bias="none",
        task_type=TaskType.SEQ_CLS,
        modules_to_save=["score"],  # train/save scalar head with LoRA adapter
    )
    model = get_peft_model(model, lora_cfg)
    freeze_non_lora_except_score(model)
    print_trainable_summary(model)
    print_gpu_memory("After RM load: ")
    return model, tokenizer


def unwrap_sequence_classifier(peft_or_base_model):
    """Return underlying AutoModelForSequenceClassification module."""
    m = peft_or_base_model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        return m.base_model.model
    return m


def reward_forward(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Manual reward pooling:
    hidden states -> last non-pad token -> scalar score head.
    """
    base = unwrap_sequence_classifier(model)
    outputs = base.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state
    last_nonpad = attention_mask.long().sum(dim=1).sub(1).clamp(min=0)
    batch_idx = torch.arange(hidden.size(0), device=hidden.device)
    pooled = hidden[batch_idx, last_nonpad]
    rewards = base.score(pooled).squeeze(-1)
    return rewards


def margin_ranking_reward_loss(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
    margin: float,
    lambda_reg: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    diff = chosen_rewards - rejected_rewards
    ranking_loss = F.relu(margin - diff).mean()
    reg_loss = (chosen_rewards.pow(2) + rejected_rewards.pow(2)).mean()
    total_loss = ranking_loss + lambda_reg * reg_loss
    with torch.no_grad():
        acc = (diff > 0).float().mean().item()
    return total_loss, {
        "loss": float(total_loss.detach().cpu()),
        "ranking_loss": float(ranking_loss.detach().cpu()),
        "reg_loss": float(reg_loss.detach().cpu()),
        "acc": acc,
        "reward_margin": float(diff.mean().detach().cpu()),
        "chosen_reward": float(chosen_rewards.mean().detach().cpu()),
        "rejected_reward": float(rejected_rewards.mean().detach().cpu()),
    }


def batch_rewards(model, tokenizer, batch, device, max_length) -> Tuple[torch.Tensor, torch.Tensor]:
    chosen_texts = make_texts(batch["prompt"], batch["chosen"])
    rejected_texts = make_texts(batch["prompt"], batch["rejected"])
    chosen_inputs = tokenize_texts(tokenizer, chosen_texts, max_length=max_length, device=device)
    rejected_inputs = tokenize_texts(tokenizer, rejected_texts, max_length=max_length, device=device)
    chosen_rewards = reward_forward(model, chosen_inputs["input_ids"], chosen_inputs["attention_mask"])
    rejected_rewards = reward_forward(model, rejected_inputs["input_ids"], rejected_inputs["attention_mask"])
    return chosen_rewards, rejected_rewards


def train_one_epoch(model, tokenizer, train_loader, optimizer, scheduler, device, max_length, grad_accum_steps, margin, lambda_reg):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running = {k: [] for k in ["loss", "ranking_loss", "reg_loss", "acc", "reward_margin", "chosen_reward", "rejected_reward"]}

    pbar = tqdm(train_loader, desc="Training C1 RM", dynamic_ncols=True)
    for step, batch in enumerate(pbar, start=1):
        chosen_rewards, rejected_rewards = batch_rewards(model, tokenizer, batch, device, max_length)
        loss, logs = margin_ranking_reward_loss(chosen_rewards, rejected_rewards, margin, lambda_reg)
        (loss / grad_accum_steps).backward()

        if step % grad_accum_steps == 0 or step == len(train_loader):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        for k, v in logs.items():
            running[k].append(v)
        pbar.set_postfix({
            "loss": f"{np.mean(running['loss'][-50:]):.4f}",
            "acc": f"{np.mean(running['acc'][-50:]):.3f}",
            "margin": f"{np.mean(running['reward_margin'][-50:]):.3f}",
        })

    return {k: float(np.mean(v)) for k, v in running.items()}


@torch.no_grad()
def evaluate(model, tokenizer, eval_loader, device, max_length: int) -> Dict[str, object]:
    model.eval()
    chosen_all, rejected_all, margins_all = [], [], []
    correct = total = 0
    for batch in tqdm(eval_loader, desc="Evaluating C1 RM", dynamic_ncols=True):
        chosen_rewards, rejected_rewards = batch_rewards(model, tokenizer, batch, device, max_length)
        margins = chosen_rewards - rejected_rewards
        chosen_all.extend(chosen_rewards.detach().float().cpu().tolist())
        rejected_all.extend(rejected_rewards.detach().float().cpu().tolist())
        margins_all.extend(margins.detach().float().cpu().tolist())
        correct += int((margins > 0).sum().item())
        total += int(margins.numel())

    accuracy = correct / max(total, 1)
    return {
        "preference_accuracy": float(accuracy),
        "n_eval": int(total),
        "chosen_rewards": chosen_all,
        "rejected_rewards": rejected_all,
        "margins": margins_all,
        "mean_chosen_reward": float(np.mean(chosen_all)) if chosen_all else math.nan,
        "mean_rejected_reward": float(np.mean(rejected_all)) if rejected_all else math.nan,
        "mean_margin": float(np.mean(margins_all)) if margins_all else math.nan,
    }


def plot_reward_histograms(eval_metrics: Dict[str, object], output_dir: Path) -> Path:
    chosen = np.array(eval_metrics["chosen_rewards"], dtype=np.float32)
    rejected = np.array(eval_metrics["rejected_rewards"], dtype=np.float32)
    margins = np.array(eval_metrics["margins"], dtype=np.float32)
    out_path = output_dir / "reward_histograms.png"

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.hist(chosen, bins=40, alpha=0.6, label="Chosen")
    plt.hist(rejected, bins=40, alpha=0.6, label="Rejected")
    plt.title("Reward distributions")
    plt.xlabel("Reward")
    plt.ylabel("Count")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.hist(margins, bins=40, alpha=0.75)
    plt.axvline(0.0, linestyle="--")
    plt.title("Reward margin: chosen - rejected")
    plt.xlabel("Margin")
    plt.ylabel("Count")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"[OK] Saved histogram plot: {out_path}")
    return out_path


def save_checkpoint(model, tokenizer, output_dir: Path, train_metrics: Dict, eval_metrics: Dict, args) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics_to_save = {
        "train_metrics": train_metrics,
        "eval_metrics": {k: v for k, v in eval_metrics.items() if k not in {"chosen_rewards", "rejected_rewards", "margins"}},
        "args": vars(args),
        "base_rm_backbone": str(config.RM_BACKBONE_NAME),
        "note": "PEFT LoRA adapter checkpoint with scalar score head saved via modules_to_save=['score'].",
    }
    with open(output_dir / "c1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, indent=2)

    with open(output_dir / "c1_eval_rewards.json", "w", encoding="utf-8") as f:
        json.dump({
            "chosen_rewards": eval_metrics["chosen_rewards"],
            "rejected_rewards": eval_metrics["rejected_rewards"],
            "margins": eval_metrics["margins"],
        }, f)

    print(f"[OK] Saved frozen RM checkpoint/tokenizer/metrics to: {output_dir}")


def save_loading_example(output_dir: Path) -> None:
    example = f"""\
# Example: load the C1 reward model checkpoint for inference.

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
import config

base_dir = r"{str(config.RM_BACKBONE_NAME)}"
adapter_dir = r"{str(output_dir)}"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=config.DTYPE,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
base_model = AutoModelForSequenceClassification.from_pretrained(
    base_dir,
    num_labels=1,
    quantization_config=bnb_config,
    torch_dtype=config.DTYPE,
    device_map={{"": 0}} if torch.cuda.is_available() else None,
    local_files_only=True,
)
base_model.config.pad_token_id = tokenizer.pad_token_id
rm_model = PeftModel.from_pretrained(base_model, adapter_dir, local_files_only=True)
rm_model.eval()
print("Loaded C1 RM adapter:", adapter_dir)
"""
    path = output_dir / "load_c1_rm_example.py"
    path.write_text(example, encoding="utf-8")
    print(f"[OK] Saved loading example: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Task C1 — Reward Model Training")
    parser.add_argument("--train_subset", type=int, default=DEFAULT_TRAIN_SUBSET)
    parser.add_argument("--eval_subset", type=int, default=DEFAULT_EVAL_SUBSET)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad_accum_steps", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--lambda_reg", type=float, default=DEFAULT_LAMBDA_REG)
    parser.add_argument("--max_seq_len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=int(getattr(config, "SEED", 42)))
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "#" * 80)
    print("# TASK C1 — Reward Model Training")
    print("#" * 80)
    print("Device:", device)
    print("Train subset:", args.train_subset)
    print("Eval subset:", args.eval_subset)
    print("Batch size:", args.batch_size)
    print("Grad accumulation:", args.grad_accum_steps)
    print("Max seq len:", args.max_seq_len)
    print("Margin:", args.margin)
    print("lambda_reg:", args.lambda_reg)
    print("Output dir:", output_dir)

    print("\nLoading HH-RLHF triples...")
    train_triples = load_and_parse_hh_rlhf(split="train", max_examples=args.train_subset)
    eval_triples = load_and_parse_hh_rlhf(split="test", max_examples=args.eval_subset)

    train_loader = DataLoader(
        RewardPairDataset(train_triples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_reward_pairs,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    eval_loader = DataLoader(
        RewardPairDataset(eval_triples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_reward_pairs,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model, tokenizer = load_tokenizer_and_reward_model()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    update_steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_training_steps = max(1, update_steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.03 * total_training_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    print("\nTraining setup:")
    print("Batches per epoch:", len(train_loader))
    print("Optimizer steps:", total_training_steps)
    print("Warmup steps:", warmup_steps)

    train_metrics = {}
    for epoch in range(1, args.epochs + 1):
        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 80)
        train_metrics = train_one_epoch(
            model=model,
            tokenizer=tokenizer,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            max_length=args.max_seq_len,
            grad_accum_steps=args.grad_accum_steps,
            margin=args.margin,
            lambda_reg=args.lambda_reg,
        )
        print("Train metrics:", json.dumps(train_metrics, indent=2))
        print_gpu_memory("After epoch: ")

    print("\n" + "#" * 80)
    print("# Evaluation")
    print("#" * 80)
    eval_metrics = evaluate(model, tokenizer, eval_loader, device, args.max_seq_len)
    eval_summary = {k: v for k, v in eval_metrics.items() if k not in {"chosen_rewards", "rejected_rewards", "margins"}}
    print("Eval metrics:", json.dumps(eval_summary, indent=2))

    if eval_metrics["preference_accuracy"] >= 0.60:
        print("[OK] Preference accuracy >= 60%")
    else:
        print("[WARNING] Preference accuracy below 60%. Consider more data, LR tuning, or another epoch.")

    plot_reward_histograms(eval_metrics, output_dir)
    save_checkpoint(model, tokenizer, output_dir, train_metrics, eval_metrics, args)
    save_loading_example(output_dir)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n" + "#" * 80)
    print("# TASK C1 COMPLETE")
    print("#" * 80)


if __name__ == "__main__":
    main()
