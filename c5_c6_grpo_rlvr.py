
# c5_c6_grpo_rlvr.py — Day 5 / Tasks C5 + C6
"""
Task C5 + C6 — Critic-free online alignment methods

C5: GRPO on HH-RLHF
  - Initialize policy from C2 SFT checkpoint pi_theta_0
  - Use frozen reference policy = same SFT checkpoint
  - Group rollout with K=2 by default
  - Score completions with frozen C1 reward model
  - Compute group-relative advantages, standardize within group
  - Use sampled-token KL approximation only; no full-vocab KL
  - Reduced online steps by default
  - Log degenerate-batch fraction

C6: RLVR on GSM8K
  - Reuse the same GRPO-style update loop
  - Initialize policy from C2 SFT checkpoint, not GRPO/DPO
  - Replace reward model with verifiable answer reward
  - Answer extractor test on 20 gold + 20 wrong samples
  - Reduced steps, max_new_tokens=64
  - Log pass@1, mean length, sampled-token KL, degenerate fraction every 25 steps

Example C5 run:
  python c5_c6_grpo_rlvr.py c5 --steps 75 --batch_size 1 --K 2 --output_dir checkpoints/c5_grpo_hh

Example C6 run:
  python c5_c6_grpo_rlvr.py c6 --steps 125 --batch_size 1 --K 2 --max_new_tokens 64 --output_dir checkpoints/c6_rlvr_gsm8k

Windows note:
  data_pipeline is imported before torch to avoid pyarrow/torch native import crash.
"""

from data_pipeline import load_and_parse_hh_rlhf

import argparse
import gc
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

import config


DEFAULT_SFT_ADAPTER_DIR = str(getattr(config, "C2_PI_THETA_0_DIR", "checkpoints/c2_sft_warmup/pi_theta_0"))
DEFAULT_RM_ADAPTER_DIR = str(getattr(config, "C1_RM_DIR", "checkpoints/c1_reward_model"))
DEFAULT_C5_OUT = str(getattr(config, "C5_OUTPUT_DIR", "checkpoints/c5_grpo_hh"))
DEFAULT_C6_OUT = str(getattr(config, "C6_OUTPUT_DIR", "checkpoints/c6_rlvr_gsm8k"))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_path(path_like: str) -> str:
    p = Path(path_like)
    if p.exists():
        return str(p)
    alt = Path.cwd() / path_like
    if alt.exists():
        return str(alt)
    return path_like


def gpu_mem(prefix=""):
    if torch.cuda.is_available():
        print(
            f"{prefix}GPU allocated={torch.cuda.memory_allocated()/1024**2:.1f} MB | "
            f"reserved={torch.cuda.memory_reserved()/1024**2:.1f} MB | "
            f"peak={torch.cuda.max_memory_allocated()/1024**2:.1f} MB"
        )


def to_jsonable(obj):
    """Recursively convert common Python/NumPy/Torch objects into JSON-safe values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if callable(obj):
        return getattr(obj, "__name__", str(obj))
    return str(obj)


def serializable_args(args):
    """Return argparse args without the non-serializable subcommand function."""
    d = vars(args).copy()
    d.pop("func", None)
    return to_jsonable(d)


def write_json(path, payload):
    """Write JSON robustly, even if payload contains Path/NumPy/Torch/callable values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Policy loading
# ---------------------------------------------------------------------------

def load_policy_tokenizer():
    is_local = os.path.isdir(str(config.POLICY_MODEL_NAME))
    tok = AutoTokenizer.from_pretrained(config.POLICY_MODEL_NAME, local_files_only=is_local)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_sft_policy(adapter_dir: str, trainable: bool):
    adapter_dir = resolve_path(adapter_dir)
    if not Path(adapter_dir).exists():
        raise FileNotFoundError(f"Missing SFT adapter: {adapter_dir}")
    is_local = os.path.isdir(str(config.POLICY_MODEL_NAME))
    base = AutoModelForCausalLM.from_pretrained(
        config.POLICY_MODEL_NAME,
        torch_dtype=getattr(config, "DTYPE", torch.bfloat16),
        local_files_only=is_local,
    )
    base.config.pad_token_id = getattr(base.config, "pad_token_id", None) or 0
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=trainable, local_files_only=True)
    model.config.use_cache = False
    if trainable:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    else:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    model.to(device())
    return model


# ---------------------------------------------------------------------------
# Log-probs, sampled-token KL, GRPO objective
# ---------------------------------------------------------------------------

def completion_logprobs(model, input_ids, attention_mask, prompt_lens):
    """Return summed and per-token log-probs for sampled completion tokens only."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_attention = attention_mask[:, 1:].float()

    bsz, tminus1 = shift_labels.shape
    idx = torch.arange(tminus1, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
    # label at shifted position j corresponds to original token position j+1
    completion_mask = (idx + 1 >= prompt_lens.unsqueeze(1)).float() * shift_attention

    logp = F.log_softmax(shift_logits, dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    seq_logp = (logp * completion_mask).sum(dim=-1)
    lengths = completion_mask.sum(dim=-1).clamp(min=1.0)
    return seq_logp, logp, completion_mask, lengths


def grpo_loss(policy, ref_policy, batch_tensors, advantages, beta_kl: float):
    input_ids = batch_tensors["input_ids"]
    attention_mask = batch_tensors["attention_mask"]
    prompt_lens = batch_tensors["prompt_lens"]

    pi_seq, pi_tok, mask, lengths = completion_logprobs(policy, input_ids, attention_mask, prompt_lens)
    with torch.no_grad():
        ref_seq, ref_tok, _, _ = completion_logprobs(ref_policy, input_ids, attention_mask, prompt_lens)

    # Sampled-token KL approximation: log pi(sampled token) - log ref(sampled token)
    sampled_kl_per_seq = ((pi_tok - ref_tok) * mask).sum(dim=-1) / lengths
    # REINFORCE-style surrogate. pi_seq has gradient; advantages are detached.
    pg_loss = -(advantages.detach() * pi_seq).mean()
    kl_loss = beta_kl * sampled_kl_per_seq.mean()
    loss = pg_loss + kl_loss

    with torch.no_grad():
        return loss, {
            "loss": float(loss.detach().cpu()),
            "pg_loss": float(pg_loss.detach().cpu()),
            "kl": float(sampled_kl_per_seq.mean().detach().cpu()),
            "mean_len": float(lengths.mean().detach().cpu()),
            "pi_minus_ref": float((pi_seq - ref_seq).mean().detach().cpu()),
        }


# ---------------------------------------------------------------------------
# Rollout helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_group(policy, tokenizer, prompts: List[str], K: int, max_new_tokens: int, temperature: float):
    policy.eval()
    all_prompts = []
    for p in prompts:
        all_prompts.extend([p] * K)
    enc = tokenizer(all_prompts, return_tensors="pt", padding=True, truncation=True, max_length=getattr(config, "MAX_PROMPT_LEN", 384))
    enc = {k: v.to(device()) for k, v in enc.items()}
    prompt_lens = enc["attention_mask"].sum(dim=1)
    gen = policy.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=0.95,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    attn = (gen != tokenizer.pad_token_id).long()
    completions = []
    for i in range(gen.size(0)):
        comp_ids = gen[i, int(prompt_lens[i].item()):]
        completions.append(tokenizer.decode(comp_ids, skip_special_tokens=True).strip())
    return {
        "input_ids": gen,
        "attention_mask": attn,
        "prompt_lens": prompt_lens,
        "prompts_repeated": all_prompts,
        "completions": completions,
    }


def standardize_group_rewards(rewards: torch.Tensor, batch_size: int, K: int):
    r = rewards.view(batch_size, K)
    means = r.mean(dim=1, keepdim=True)
    stds = r.std(dim=1, keepdim=True, unbiased=False)
    degenerate = (stds.squeeze(1) < 1e-6)
    adv = (r - means) / (stds + 1e-6)
    return adv.view(-1), float(degenerate.float().mean().item())


# ---------------------------------------------------------------------------
# C5 Reward model scoring
# ---------------------------------------------------------------------------

def load_reward_model(rm_adapter_dir: str, rm_device: str):
    rm_adapter_dir = resolve_path(rm_adapter_dir)
    if not Path(rm_adapter_dir).exists():
        raise FileNotFoundError(f"Missing C1 reward model adapter: {rm_adapter_dir}")
    tok = AutoTokenizer.from_pretrained(rm_adapter_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=getattr(config, "DTYPE", torch.bfloat16),
        bnb_4bit_use_double_quant=True,
    )
    local = os.path.isdir(str(config.RM_BACKBONE_NAME))
    base = AutoModelForSequenceClassification.from_pretrained(
        config.RM_BACKBONE_NAME,
        num_labels=1,
        quantization_config=qcfg,
        torch_dtype=getattr(config, "DTYPE", torch.bfloat16),
        device_map={"": 0} if rm_device == "cuda" and torch.cuda.is_available() else None,
        local_files_only=local,
    )
    base.config.pad_token_id = tok.pad_token_id
    rm = PeftModel.from_pretrained(base, rm_adapter_dir, local_files_only=True)
    rm.eval()
    for p in rm.parameters():
        p.requires_grad_(False)
    if rm_device == "cuda" and torch.cuda.is_available():
        rm.to("cuda")
    return rm, tok


def unwrap_seq_cls(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model

@torch.no_grad()
def rm_rewards(rm, rm_tok, prompts: List[str], completions: List[str], max_len: int):
    texts = [p.rstrip() + " " + c.strip() for p, c in zip(prompts, completions)]
    enc = rm_tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    dev = next(rm.parameters()).device
    enc = {k: v.to(dev) for k, v in enc.items()}
    base = unwrap_seq_cls(rm)
    out = base.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False, return_dict=True)
    hidden = out.last_hidden_state
    last = enc["attention_mask"].long().sum(dim=1).sub(1).clamp(min=0)
    idx = torch.arange(hidden.size(0), device=hidden.device)
    rew = base.score(hidden[idx, last]).squeeze(-1)
    return rew.detach().float().cpu()


class HHPromptDataset(Dataset):
    def __init__(self, triples):
        self.triples = triples
    def __len__(self):
        return len(self.triples)
    def __getitem__(self, idx):
        return self.triples[idx].prompt

def prompt_collate(batch):
    return list(batch)


# ---------------------------------------------------------------------------
# C6 GSM8K verifiable reward
# ---------------------------------------------------------------------------

def extract_final_number(text: str) -> Optional[str]:
    # Prefer GSM8K gold format #### number if present.
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    # Then common boxed/final answer patterns.
    patterns = [
        r"(?:answer is|final answer is|therefore|so)\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)",
        r"\$?([-+]?\d[\d,]*(?:\.\d+)?)\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, text.strip(), flags=re.IGNORECASE)
        if m:
            return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "")
    return None


def numeric_equal(a: Optional[str], b: Optional[str], tol=1e-4) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return a.strip() == b.strip()


def gsm_prompt(question: str) -> str:
    return "Human: Solve the following math problem. Show your reasoning and end with the final numeric answer.\n\n" + question.strip() + "\n\nAssistant:"


class GSM8KPromptDataset(Dataset):
    def __init__(self, split: str, max_examples: int):
        ds = load_dataset("openai/gsm8k", "main", split=split)
        if max_examples is not None:
            ds = ds.select(range(min(max_examples, len(ds))))
        self.rows = list(ds)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]
        gold = extract_final_number(row["answer"])
        return {"prompt": gsm_prompt(row["question"]), "gold": gold, "question": row["question"], "answer": row["answer"]}

def gsm_collate(batch):
    return {k: [x[k] for x in batch] for k in batch[0].keys()}


def test_answer_extractor():
    ds = load_dataset("openai/gsm8k", "main", split="train[:20]")
    gold_ok = 0
    wrong_ok = 0
    tests = []
    for row in ds:
        gold = extract_final_number(row["answer"])
        pred_text = "Reasoning... Therefore the answer is " + str(gold)
        wrong_text = "Reasoning... Therefore the answer is 999999"
        if numeric_equal(extract_final_number(pred_text), gold):
            gold_ok += 1
        if not numeric_equal(extract_final_number(wrong_text), gold):
            wrong_ok += 1
        tests.append({"gold": gold, "gold_pred": extract_final_number(pred_text), "wrong_pred": extract_final_number(wrong_text)})
    print("\n" + "#" * 80)
    print("# C6 answer extractor test")
    print("#" * 80)
    print(f"20 gold samples correct : {gold_ok}/20")
    print(f"20 wrong samples rejected: {wrong_ok}/20")
    if gold_ok < 20 or wrong_ok < 20:
        print("[WARNING] Extractor test not perfect; inspect c6_extractor_test.json")
    return {"gold_ok": gold_ok, "wrong_ok": wrong_ok, "tests": tests}


def verifiable_rewards(completions: List[str], golds: List[str]):
    rewards = []
    preds = []
    for c, g in zip(completions, golds):
        pred = extract_final_number(c)
        preds.append(pred)
        rewards.append(1.0 if numeric_equal(pred, g) else 0.0)
    return torch.tensor(rewards, dtype=torch.float32), preds


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------

def save_policy(policy, tokenizer, output_dir: Path, name: str, metrics: Dict):
    ckpt = output_dir / name
    ckpt.mkdir(parents=True, exist_ok=True)
    policy.eval()
    policy.save_pretrained(str(ckpt))
    tokenizer.save_pretrained(str(ckpt))
    write_json(ckpt / "manifest.json", metrics)
    print(f"[OK] Saved checkpoint: {ckpt}")
    return ckpt


def train_c5(args):
    set_seed(args.seed)
    dev = device()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    tokenizer = load_policy_tokenizer()
    policy = load_sft_policy(args.sft_adapter_dir, trainable=True)
    ref_policy = load_sft_policy(args.sft_adapter_dir, trainable=False)
    rm, rm_tok = load_reward_model(args.rm_adapter_dir, args.rm_device)
    gpu_mem("After C5 model load: ")

    triples = load_and_parse_hh_rlhf(split="train", max_examples=args.train_subset)
    loader = DataLoader(HHPromptDataset(triples), batch_size=args.batch_size, shuffle=True, collate_fn=prompt_collate)
    it = iter(loader)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)

    logs = []
    degens = []
    for step in tqdm(range(1, args.steps + 1), desc="C5 GRPO"):
        try:
            prompts = next(it)
        except StopIteration:
            it = iter(loader); prompts = next(it)

        rollout = generate_group(policy, tokenizer, prompts, args.K, args.max_new_tokens, args.temperature)
        rewards = rm_rewards(rm, rm_tok, rollout["prompts_repeated"], rollout["completions"], args.rm_max_len)
        adv, deg = standardize_group_rewards(rewards, len(prompts), args.K)
        degens.append(deg)

        batch_t = {"input_ids": rollout["input_ids"].to(dev), "attention_mask": rollout["attention_mask"].to(dev), "prompt_lens": rollout["prompt_lens"].to(dev)}
        loss, m = grpo_loss(policy, ref_policy, batch_t, adv.to(dev), args.beta_kl)
        (loss / args.grad_accum_steps).backward()
        if step % args.grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)

        rec = {"step": step, "reward_mean": float(rewards.mean()), "reward_std": float(rewards.std(unbiased=False)), "degenerate": deg, **m}
        logs.append(rec)
        if step % args.log_every == 0 or step == 1:
            print(f"[C5] step={step} loss={m['loss']:.4f} rew={rec['reward_mean']:.3f} kl={m['kl']:.4f} deg_frac_recent={np.mean(degens[-args.log_every:]):.3f}")

    metrics = {"task": "C5_GRPO_HH_RLHF", "args": serializable_args(args), "logs": logs, "degenerate_fraction": float(np.mean(degens))}
    write_json(out / "c5_grpo_metrics.json", metrics)
    save_policy(policy, tokenizer, out, "pi_grpo_hh", metrics)


def train_c6(args):
    set_seed(args.seed)
    dev = device()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    extractor_metrics = test_answer_extractor()
    write_json(out / "c6_extractor_test.json", extractor_metrics)

    tokenizer = load_policy_tokenizer()
    policy = load_sft_policy(args.sft_adapter_dir, trainable=True)  # explicitly SFT init
    ref_policy = load_sft_policy(args.sft_adapter_dir, trainable=False)
    gpu_mem("After C6 model load: ")

    ds = GSM8KPromptDataset("train", args.train_subset)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=gsm_collate)
    it = iter(loader)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)
    logs, degens, pass1s = [], [], []

    for step in tqdm(range(1, args.steps + 1), desc="C6 RLVR"):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        prompts = batch["prompt"]
        golds = batch["gold"]
        repeated_golds = []
        for g in golds: repeated_golds.extend([g] * args.K)

        rollout = generate_group(policy, tokenizer, prompts, args.K, args.max_new_tokens, args.temperature)
        rewards, preds = verifiable_rewards(rollout["completions"], repeated_golds)
        adv, deg = standardize_group_rewards(rewards, len(prompts), args.K)
        degens.append(deg)
        # pass@1 = first completion in each group correct
        first_rewards = rewards.view(len(prompts), args.K)[:, 0]
        pass1s.append(float(first_rewards.mean().item()))

        batch_t = {"input_ids": rollout["input_ids"].to(dev), "attention_mask": rollout["attention_mask"].to(dev), "prompt_lens": rollout["prompt_lens"].to(dev)}
        loss, m = grpo_loss(policy, ref_policy, batch_t, adv.to(dev), args.beta_kl)
        (loss / args.grad_accum_steps).backward()
        if step % args.grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)

        rec = {"step": step, "pass_at_1": pass1s[-1], "reward_mean": float(rewards.mean()), "degenerate": deg, **m}
        logs.append(rec)
        if step % args.log_every == 0 or step == 1:
            print(f"[C6] step={step} pass@1_recent={np.mean(pass1s[-args.log_every:]):.3f} len={m['mean_len']:.1f} kl={m['kl']:.4f} deg_recent={np.mean(degens[-args.log_every:]):.3f}")

    metrics = {"task": "C6_RLVR_GSM8K", "args": serializable_args(args), "extractor": {k:v for k,v in extractor_metrics.items() if k!='tests'}, "logs": logs, "pass_at_1_mean": float(np.mean(pass1s)), "degenerate_fraction": float(np.mean(degens))}
    write_json(out / "c6_rlvr_metrics.json", metrics)
    save_policy(policy, tokenizer, out, "pi_rlvr_gsm8k", metrics)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="Task C5 + C6: GRPO and RLVR")
    sub = p.add_subparsers(dest="task", required=True)

    def common(sp):
        sp.add_argument("--sft_adapter_dir", type=str, default=DEFAULT_SFT_ADAPTER_DIR)
        sp.add_argument("--train_subset", type=int, default=8000)
        sp.add_argument("--batch_size", type=int, default=1)
        sp.add_argument("--K", type=int, default=2)
        sp.add_argument("--steps", type=int, default=75)
        sp.add_argument("--grad_accum_steps", type=int, default=4)
        sp.add_argument("--lr", type=float, default=5e-6)
        sp.add_argument("--beta_kl", type=float, default=0.02)
        sp.add_argument("--temperature", type=float, default=0.8)
        sp.add_argument("--max_new_tokens", type=int, default=96)
        sp.add_argument("--log_every", type=int, default=25)
        sp.add_argument("--seed", type=int, default=int(getattr(config, "SEED", 42)))

    c5 = sub.add_parser("c5", help="GRPO on HH-RLHF with frozen RM")
    common(c5)
    c5.set_defaults(func=train_c5)
    c5.add_argument("--output_dir", type=str, default=DEFAULT_C5_OUT)
    c5.add_argument("--rm_adapter_dir", type=str, default=DEFAULT_RM_ADAPTER_DIR)
    c5.add_argument("--rm_device", type=str, default="cuda", choices=["cuda", "cpu"])
    c5.add_argument("--rm_max_len", type=int, default=int(getattr(config, "MAX_SEQ_LEN", 512)))

    c6 = sub.add_parser("c6", help="RLVR on GSM8K with verifiable reward")
    common(c6)
    c6.set_defaults(func=train_c6)
    c6.add_argument("--output_dir", type=str, default=DEFAULT_C6_OUT)
    c6.set_defaults(steps=125, max_new_tokens=64)
    return p


def main():
    args = build_parser().parse_args()
    print("\n" + "#" * 80)
    print(f"# Running {args.task.upper()} — critic-free online method")
    print("#" * 80)
    print(json.dumps(serializable_args(args), indent=2, ensure_ascii=False))
    args.func(args)
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
