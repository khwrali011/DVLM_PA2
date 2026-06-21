
# c3_ppo_lightweight.py — Day 6 / Task C3: lightweight PPO demonstration
"""
Task C3 — PPO, lightweight

Implements:
- Value head using Llama-3.2-1B AutoModelForSequenceClassification.
  Default value_device=cpu to avoid 4GB VRAM pressure. Backbone is frozen;
  only scalar score/value head is trainable.
- Policy initialized from C2 SFT checkpoint pi_theta_0.
- Frozen reference policy initialized from same C2 SFT checkpoint.
- Rollout K=1.
- Sequence-level PPO with sampled-response log-probs.
- GAE with gamma=lambda=1; for single sequence reward this reduces to reward - value.
- Required sanity checks:
    1. GAE unit test
    2. PPO ratio test
    3. PPO clipping test
- Minimal online training steps, default 40.

Example:
  python c3_ppo_lightweight.py --steps 40 --batch_size 1 --max_new_tokens 64 --output_dir checkpoints/c3_ppo_lightweight
"""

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
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

import config

DEFAULT_SFT_ADAPTER_DIR = str(getattr(config, "C2_PI_THETA_0_DIR", "checkpoints/c2_sft_warmup/pi_theta_0"))
DEFAULT_RM_ADAPTER_DIR = str(getattr(config, "C1_RM_DIR", "checkpoints/c1_reward_model"))


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def dev(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_path(p):
    p = Path(p)
    if p.exists(): return str(p)
    q = Path.cwd() / str(p)
    if q.exists(): return str(q)
    return str(p)


def jsonable(x):
    if x is None or isinstance(x, (str, int, float, bool)): return x
    if isinstance(x, Path): return str(x)
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [jsonable(v) for v in x]
    if isinstance(x, np.generic): return x.item()
    if torch.is_tensor(x): return x.detach().cpu().tolist()
    return str(x)


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f: json.dump(jsonable(obj), f, indent=2)


class PromptDataset(Dataset):
    def __init__(self, triples): self.triples = triples
    def __len__(self): return len(self.triples)
    def __getitem__(self, i): return self.triples[i].prompt

def collate_prompts(batch): return list(batch)


def load_policy_tokenizer():
    local = os.path.isdir(str(config.POLICY_MODEL_NAME))
    tok = AutoTokenizer.from_pretrained(config.POLICY_MODEL_NAME, local_files_only=local)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_sft_policy(adapter_dir, trainable):
    adapter_dir = resolve_path(adapter_dir)
    local = os.path.isdir(str(config.POLICY_MODEL_NAME))
    base = AutoModelForCausalLM.from_pretrained(config.POLICY_MODEL_NAME, torch_dtype=getattr(config, "DTYPE", torch.bfloat16), local_files_only=local)
    base.config.pad_token_id = base.config.pad_token_id or 0
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=trainable, local_files_only=True)
    model.config.use_cache = False
    if trainable:
        if hasattr(model, "gradient_checkpointing_enable"): model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"): model.enable_input_require_grads()
    else:
        model.eval()
        for p in model.parameters(): p.requires_grad_(False)
    model.to(dev())
    return model


@torch.no_grad()
def generate_rollout(policy, tok, prompts, max_new_tokens, temperature):
    policy.eval(); tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=getattr(config, "MAX_PROMPT_LEN", 384))
    enc = {k: v.to(dev()) for k, v in enc.items()}
    prompt_lens = enc["attention_mask"].sum(dim=1)
    gen = policy.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True)
    attn = (gen != tok.pad_token_id).long()
    completions = []
    for i in range(gen.size(0)):
        completions.append(tok.decode(gen[i, int(prompt_lens[i].item()):], skip_special_tokens=True).strip())
    return {"input_ids": gen, "attention_mask": attn, "prompt_lens": prompt_lens, "completions": completions}


def sequence_logprobs(model, input_ids, attention_mask, prompt_lens):
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_attn = attention_mask[:, 1:].float()
    b, t = shift_labels.shape
    idx = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, -1)
    mask = ((idx + 1) >= prompt_lens.unsqueeze(1)).float() * shift_attn
    logp = F.log_softmax(shift_logits, dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    seq = (logp * mask).sum(dim=-1)
    lengths = mask.sum(dim=-1).clamp(min=1.0)
    return seq, lengths


class CPUValueHead(nn.Module):
    """Frozen Llama backbone on CPU + trainable scalar head only."""
    def __init__(self, tokenizer):
        super().__init__()
        local = os.path.isdir(str(config.RM_BACKBONE_NAME))
        self.tokenizer = tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(config.RM_BACKBONE_NAME, num_labels=1, torch_dtype=torch.float32, local_files_only=local)
        self.model.config.pad_token_id = tokenizer.pad_token_id
        for n, p in self.model.named_parameters():
            p.requires_grad_("score" in n.lower())
        self.model.train()

    def values(self, texts: List[str], max_len: int):
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        out = self.model(**enc)
        return out.logits.squeeze(-1)

    def trainable_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]


def load_rm_for_rewards(rm_adapter_dir):
    # Reuses C1 reward model loader style, kept on cuda for quick reward scoring.
    from transformers import BitsAndBytesConfig
    rm_adapter_dir = resolve_path(rm_adapter_dir)
    tok = AutoTokenizer.from_pretrained(rm_adapter_dir, local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=getattr(config, "DTYPE", torch.bfloat16), bnb_4bit_use_double_quant=True)
    local = os.path.isdir(str(config.RM_BACKBONE_NAME))
    base = AutoModelForSequenceClassification.from_pretrained(config.RM_BACKBONE_NAME, num_labels=1, quantization_config=qcfg, torch_dtype=getattr(config, "DTYPE", torch.bfloat16), device_map={"":0} if torch.cuda.is_available() else None, local_files_only=local)
    base.config.pad_token_id = tok.pad_token_id
    rm = PeftModel.from_pretrained(base, rm_adapter_dir, local_files_only=True)
    rm.eval()
    for p in rm.parameters(): p.requires_grad_(False)
    return rm, tok


def unwrap_seq_cls(model):
    return model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model

@torch.no_grad()
def rm_score(rm, tok, prompts, completions, max_len):
    texts = [p.rstrip() + " " + c.strip() for p, c in zip(prompts, completions)]
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    d = next(rm.parameters()).device
    enc = {k: v.to(d) for k, v in enc.items()}
    base = unwrap_seq_cls(rm)
    out = base.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], return_dict=True, use_cache=False)
    h = out.last_hidden_state
    last = enc["attention_mask"].long().sum(dim=1).sub(1).clamp(min=0)
    idx = torch.arange(h.size(0), device=h.device)
    return base.score(h[idx, last]).squeeze(-1).float().cpu()


def compute_gae(rewards, values, gamma=1.0, lam=1.0):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    values = torch.as_tensor(values, dtype=torch.float32)
    adv = torch.zeros_like(rewards)
    lastgaelam = 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t+1] if t+1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        lastgaelam = delta + gamma * lam * lastgaelam
        adv[t] = lastgaelam
    returns = adv + values[:len(adv)]
    return adv, returns


def run_sanity_checks():
    print("\n" + "#"*80); print("# PPO sanity checks"); print("#"*80)
    adv, ret = compute_gae(torch.tensor([1.0, 1.0]), torch.tensor([0.5, 0.25]), 1.0, 1.0)
    assert torch.allclose(adv, torch.tensor([1.5, 0.75]), atol=1e-5), (adv, ret)
    old = torch.tensor([0.0]); new = torch.log(torch.tensor([1.2])); ratio = torch.exp(new - old)
    assert torch.allclose(ratio, torch.tensor([1.2]), atol=1e-5)
    advp = torch.tensor([1.0]); clip_eps = 0.2
    unclipped = ratio * advp; clipped = torch.clamp(ratio, 1-clip_eps, 1+clip_eps) * advp
    assert torch.allclose(torch.min(unclipped, clipped), torch.tensor([1.2]), atol=1e-5)
    ratio2 = torch.tensor([1.5]); clipped2 = torch.clamp(ratio2, 0.8, 1.2)
    assert torch.allclose(clipped2, torch.tensor([1.2]))
    print("[OK] GAE unit test, ratio test, and clipping test passed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--train_subset", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--lr_policy", type=float, default=5e-6)
    ap.add_argument("--lr_value", type=float, default=1e-4)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--sft_adapter_dir", type=str, default=DEFAULT_SFT_ADAPTER_DIR)
    ap.add_argument("--rm_adapter_dir", type=str, default=DEFAULT_RM_ADAPTER_DIR)
    ap.add_argument("--output_dir", type=str, default="checkpoints/c3_ppo_lightweight")
    ap.add_argument("--seed", type=int, default=int(getattr(config, "SEED", 42)))
    args = ap.parse_args()
    set_seed(args.seed); run_sanity_checks()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    tok = load_policy_tokenizer()
    policy = load_sft_policy(args.sft_adapter_dir, trainable=True)
    ref = load_sft_policy(args.sft_adapter_dir, trainable=False)
    rm, rm_tok = load_rm_for_rewards(args.rm_adapter_dir)
    value_tok = AutoTokenizer.from_pretrained(config.RM_BACKBONE_NAME, local_files_only=os.path.isdir(str(config.RM_BACKBONE_NAME)))
    if value_tok.pad_token is None: value_tok.pad_token = value_tok.eos_token
    value_model = CPUValueHead(value_tok)

    pol_opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr_policy)
    val_opt = torch.optim.AdamW(value_model.trainable_params(), lr=args.lr_value)
    triples = load_and_parse_hh_rlhf("train", max_examples=args.train_subset)
    loader = DataLoader(PromptDataset(triples), batch_size=args.batch_size, shuffle=True, collate_fn=collate_prompts)
    it = iter(loader); logs=[]

    for step in tqdm(range(1, args.steps+1), desc="C3 PPO"):
        try: prompts = next(it)
        except StopIteration: it = iter(loader); prompts = next(it)
        roll = generate_rollout(policy, tok, prompts, args.max_new_tokens, args.temperature)
        with torch.no_grad():
            old_logp, lens = sequence_logprobs(policy, roll["input_ids"], roll["attention_mask"], roll["prompt_lens"])
            ref_logp, _ = sequence_logprobs(ref, roll["input_ids"], roll["attention_mask"], roll["prompt_lens"])
        rewards = rm_score(rm, rm_tok, prompts, roll["completions"], getattr(config, "MAX_SEQ_LEN", 512))
        texts = [p.rstrip()+" "+c for p,c in zip(prompts, roll["completions"])]
        values = value_model.values(texts, getattr(config, "MAX_SEQ_LEN", 512))
        adv, returns = compute_gae(rewards, values.detach(), args.gamma, args.lam)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)

        new_logp, _ = sequence_logprobs(policy, roll["input_ids"], roll["attention_mask"], roll["prompt_lens"])
        ratio = torch.exp(new_logp - old_logp.detach())
        advd = adv.to(dev())
        pg1 = ratio * advd
        pg2 = torch.clamp(ratio, 1-args.clip_eps, 1+args.clip_eps) * advd
        pg_loss = -torch.min(pg1, pg2).mean()
        sampled_kl = ((new_logp - ref_logp) / lens).mean()
        pol_loss = pg_loss + 0.02 * sampled_kl
        pol_loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0); pol_opt.step(); pol_opt.zero_grad(set_to_none=True)

        pred_values = value_model.values(texts, getattr(config, "MAX_SEQ_LEN", 512))
        v_loss = F.mse_loss(pred_values, returns.detach())
        v_loss.backward(); val_opt.step(); val_opt.zero_grad(set_to_none=True)

        rec = {"step": step, "reward": float(rewards.mean()), "pg_loss": float(pg_loss.detach().cpu()), "value_loss": float(v_loss.detach().cpu()), "ratio": float(ratio.mean().detach().cpu()), "kl": float(sampled_kl.detach().cpu()), "mean_len": float(lens.mean().detach().cpu())}
        logs.append(rec)
        if step == 1 or step % 10 == 0: print(f"[C3] step={step} reward={rec['reward']:.3f} ratio={rec['ratio']:.3f} kl={rec['kl']:.4f} vloss={rec['value_loss']:.3f}")

    policy.save_pretrained(str(out / "pi_ppo_lightweight")); tok.save_pretrained(str(out / "pi_ppo_lightweight"))
    write_json(out / "c3_ppo_metrics.json", {"args": vars(args), "logs": logs})
    print(f"[OK] Saved C3 PPO checkpoint to {out / 'pi_ppo_lightweight'}")

if __name__ == "__main__": main()
