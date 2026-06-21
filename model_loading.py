"""
model_loading.py — Task C0.2: Model and Tokenizer Loading

Loads:
    - Policy model: SmolLM2-360M (bf16) + tokenizer
        * pad_token = eos_token
        * padding_side = "left"  (required for decoder-only generation)
        * gradient checkpointing enabled
    - Reward/Value backbone: Llama-3.2-1B-Instruct (4-bit via bitsandbytes)
        * loaded separately, used by Task C1 (reward model) and Task C3 (value model)

Also provides a helper to print parameter counts and GPU memory footprint
(C0.2.9).

IMPORTANT: Llama-3.2-1B-Instruct is gated. You must:
  1. Accept the license at https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
  2. huggingface-cli login  (or set HF_TOKEN env var / use login() in notebook)
See 00_setup.md for details.
"""

import gc
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
)

import config


# ---------------------------------------------------------------------------
# Policy model (SmolLM2-360M)
# ---------------------------------------------------------------------------

def load_policy_model_and_tokenizer():
    """
    Load the SmolLM2-360M policy model + tokenizer with the settings required
    by C0.2.6 and C0.2.8.

    Returns:
        model, tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(config.POLICY_MODEL_NAME)

    # C0.2.6: pad token = eos token, left padding for decoder-only generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        config.POLICY_MODEL_NAME,
        torch_dtype=config.DTYPE,
    )
    model.to(config.DEVICE)

    # C0.2.8: enable gradient checkpointing
    model.gradient_checkpointing_enable()
    # Required when combining gradient checkpointing with PEFT/LoRA (see
    # lora_setup.py) — call AFTER LoRA is applied as well, but enabling here
    # is also fine; we re-call it after get_peft_model in lora_setup.py.

    model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


# ---------------------------------------------------------------------------
# Reward / Value backbone (Llama-3.2-1B-Instruct, 4-bit)
# ---------------------------------------------------------------------------

def load_rm_backbone_and_tokenizer(num_labels: int = 1):
    """
    Load meta-llama/Llama-3.2-1B-Instruct as a sequence classifier (scalar
    output head) in 4-bit, for use as the reward model backbone (Task C1)
    and value model backbone (Task C3).

    Args:
        num_labels: 1 for a scalar regression head (reward / value).

    Returns:
        model, tokenizer

    Raises:
        OSError / EnvironmentError if you have not accepted the Llama-3.2
        license or are not logged in to HuggingFace — see 00_setup.md.
    """
    tokenizer = AutoTokenizer.from_pretrained(config.RM_BACKBONE_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # NOTE: For the reward model we use RIGHT padding (see Task C1 guidance —
    # we manually find the last non-pad token). Left padding is only required
    # for the *policy* model's autoregressive generation.
    tokenizer.padding_side = "right"

    quant_config = None
    if config.USE_4BIT_RM_BACKBONE:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=config.DTYPE,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        config.RM_BACKBONE_NAME,
        num_labels=num_labels,
        quantization_config=quant_config,
        torch_dtype=config.DTYPE,
        device_map={"": 0} if config.DEVICE == "cuda" else None,
    )

    model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


# ---------------------------------------------------------------------------
# Memory / parameter count verification (C0.2.9)
# ---------------------------------------------------------------------------

def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_stats(model, name: str):
    total = count_parameters(model)
    trainable = count_trainable_parameters(model)
    print(f"\n[{name}] Total params: {total:,} | Trainable params: {trainable:,} "
          f"({100 * trainable / total:.4f}%)")

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        print(f"[{name}] GPU memory allocated: {allocated:.1f} MB | reserved: {reserved:.1f} MB")
    else:
        print(f"[{name}] CUDA not available — running on CPU, memory stats skipped.")


def free_model(model):
    """Delete a model and free GPU memory (useful for isolated mem measurements)."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    print("Loading policy model (SmolLM2-360M)...")
    policy_model, policy_tokenizer = load_policy_model_and_tokenizer()
    print_model_stats(policy_model, "Policy (SmolLM2-360M)")

    free_model(policy_model)

    print("\nLoading RM/value backbone (Llama-3.2-1B-Instruct, 4-bit)...")
    rm_backbone, rm_tokenizer = load_rm_backbone_and_tokenizer(num_labels=1)
    print_model_stats(rm_backbone, "RM/Value backbone (Llama-3.2-1B-Instruct, 4-bit)")
