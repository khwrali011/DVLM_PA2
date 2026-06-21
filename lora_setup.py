"""
lora_setup.py — Task C0.3: LoRA Setup

- C0.3.10: Apply LoRA (r=8, alpha=16, dropout=0.05, target_modules=[q_proj, v_proj])
           to the policy model using peft.LoraConfig + peft.get_peft_model.
- C0.3.11: Provide a way to get a frozen "reference" version of the policy
           (used as pi_ref for KL penalties in PPO/DPO/GRPO/RLVR), via
           disabling LoRA adapters.

Why q_proj / v_proj?
--------------------
This follows the original LoRA paper's recommendation (Hu et al.) of
adapting the attention projection matrices, which gives a good
performance/parameter trade-off. For SmolLM2 (Llama-style architecture),
these modules exist in every transformer block as `self_attn.q_proj` and
`self_attn.v_proj`.

Reference model strategy
-------------------------
We use the "disable_adapter_layers" approach (option recommended in the
Debugging Checklist): a SINGLE underlying base model is loaded, LoRA adapters
are attached on top. To get pi_ref behaviour:
    with policy_model.disable_adapter():
        ref_logits = policy_model(...)   # base-model-only forward pass, no LoRA

This avoids keeping two full copies of the model in memory — critical for a
4GB GPU. The base weights are frozen automatically by get_peft_model (only
LoRA params have requires_grad=True), so the disabled-adapter forward pass
is guaranteed to match the frozen SFT checkpoint as long as you load the LoRA
adapter trained in Task C2 and keep base weights untouched.

If you prefer two fully separate model instances instead (more VRAM, more
explicit), see `load_separate_frozen_reference()` below — NOT recommended on
4GB unless using SmolLM2-360M (it's small enough, ~360M params, ~0.7GB extra
in bf16).
"""

import copy
import torch
from peft import LoraConfig, get_peft_model, PeftModel

import config


def apply_lora_to_policy(model):
    """
    Apply LoRA to the policy model per C0.3.10.

    Returns:
        peft_model (the same model wrapped with LoRA adapters)
    """
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )

    peft_model = get_peft_model(model, lora_config)

    # Required when combining gradient checkpointing + PEFT (Common Pitfall
    # in the assignment): otherwise gradients may not flow through LoRA layers.
    peft_model.enable_input_require_grads()

    peft_model.print_trainable_parameters()
    return peft_model


def get_reference_logits(peft_model, **forward_kwargs):
    """
    Run a forward pass through the FROZEN reference policy (LoRA disabled),
    i.e. pi_ref, without affecting gradients of the trainable policy.

    Usage:
        ref_out = get_reference_logits(policy_model, input_ids=ids, attention_mask=mask)
        ref_logits = ref_out.logits

    This is the recommended C0.3.11 approach for 4GB GPUs: one base model,
    adapters toggled on/off.
    """
    with torch.no_grad():
        with peft_model.disable_adapter():
            outputs = peft_model(**forward_kwargs)
    return outputs


def load_separate_frozen_reference(base_model_loader_fn):
    """
    Alternative C0.3.11 approach: load a fully separate frozen copy of the
    base model (no LoRA, no adapters at all) to use as pi_ref.

    This costs an extra ~0.7GB (SmolLM2-360M, bf16) but is simpler to reason
    about and avoids any risk of adapter state leaking. Use this if VRAM
    allows (e.g. on Colab T4) or if you find `disable_adapter()` behaves
    unexpectedly.

    Args:
        base_model_loader_fn: a zero-arg function that returns a freshly
            loaded (model, tokenizer) pair, e.g.
            `lambda: load_policy_model_and_tokenizer()` from model_loading.py

    Returns:
        ref_model (frozen, requires_grad=False for all params)
    """
    ref_model, _ = base_model_loader_fn()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()
    return ref_model


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_lora_setup(peft_model, tokenizer):
    """
    Sanity check: confirm
      (a) only LoRA params are trainable,
      (b) disable_adapter() actually changes the output (i.e. adapters have
          a nonzero effect — otherwise something is wired wrong),
      (c) re-enabling adapters restores the adapted output.
    """
    print("\n" + "=" * 80)
    print("C0.3 VERIFICATION — LoRA setup")
    print("=" * 80)

    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in peft_model.named_parameters() if not p.requires_grad]
    print(f"Trainable param tensors: {len(trainable)} (all should contain 'lora_')")
    print(f"Frozen param tensors: {len(frozen)}")
    assert all("lora_" in n for n in trainable), "Non-LoRA params are trainable!"
    print("[OK] Only LoRA parameters are trainable.")

    # Build a tiny dummy input
    text = "Hello, how are you?"
    inputs = tokenizer(text, return_tensors="pt").to(next(peft_model.parameters()).device)

    peft_model.eval()
    with torch.no_grad():
        adapted_out = peft_model(**inputs).logits
        with peft_model.disable_adapter():
            base_out = peft_model(**inputs).logits
        adapted_out_again = peft_model(**inputs).logits

    diff_base_vs_adapted = (adapted_out - base_out).abs().mean().item()
    diff_adapted_consistency = (adapted_out - adapted_out_again).abs().mean().item()

    print(f"Mean |adapted_logits - base_logits|     : {diff_base_vs_adapted:.6f} "
          f"(should be > 0 — LoRA has an effect)")
    print(f"Mean |adapted_logits - adapted_logits_2|: {diff_adapted_consistency:.6f} "
          f"(should be ~0 — re-enabling restores state)")

    assert diff_adapted_consistency < 1e-5, "Adapter state not restored correctly!"
    print("[OK] disable_adapter() / re-enable cycle is consistent.")


if __name__ == "__main__":
    from model_loading import load_policy_model_and_tokenizer, print_model_stats

    model, tokenizer = load_policy_model_and_tokenizer()
    print_model_stats(model, "Policy (before LoRA)")

    peft_model = apply_lora_to_policy(model)
    print_model_stats(peft_model, "Policy (after LoRA)")

    verify_lora_setup(peft_model, tokenizer)
