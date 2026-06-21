"""
test_local_model_loading.py

Tests whether policy and RM/value backbone can be loaded from local folders.

Run:
    python test_local_model_loading.py
"""

import os

# Force offline mode for the test.
# If something is missing locally, this test should fail instead of downloading.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
)

import config


def load_policy_local():
    print("\n" + "=" * 80)
    print("Loading policy model from local folder")
    print("=" * 80)
    print("Path:", config.POLICY_MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(
        config.POLICY_MODEL_NAME,
        local_files_only=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        config.POLICY_MODEL_NAME,
        torch_dtype=config.DTYPE,
        local_files_only=True,
    )

    model.config.pad_token_id = tokenizer.pad_token_id

    print("[OK] Policy loaded locally")
    print("Tokenizer pad_token:", tokenizer.pad_token)
    print("Model dtype:", next(model.parameters()).dtype)

    return model, tokenizer


def load_rm_local():
    print("\n" + "=" * 80)
    print("Loading RM/value backbone from local folder")
    print("=" * 80)
    print("Path:", config.RM_BACKBONE_NAME)

    tokenizer = AutoTokenizer.from_pretrained(
        config.RM_BACKBONE_NAME,
        local_files_only=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if config.USE_4BIT_RM_BACKBONE:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=config.DTYPE,
            bnb_4bit_use_double_quant=True,
        )
    else:
        quant_config = None

    model = AutoModelForSequenceClassification.from_pretrained(
        config.RM_BACKBONE_NAME,
        num_labels=1,
        quantization_config=quant_config,
        torch_dtype=config.DTYPE,
        device_map={"": 0} if config.DEVICE == "cuda" else None,
        local_files_only=True,
    )

    model.config.pad_token_id = tokenizer.pad_token_id

    print("[OK] RM/value backbone loaded locally")
    print("Tokenizer pad_token:", tokenizer.pad_token)

    return model, tokenizer


def main():
    policy_model, policy_tokenizer = load_policy_local()

    # Free before loading RM to reduce VRAM use.
    del policy_model
    del policy_tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rm_model, rm_tokenizer = load_rm_local()

    del rm_model
    del rm_tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n" + "#" * 80)
    print("# LOCAL MODEL LOADING TEST PASSED")
    print("#" * 80)


if __name__ == "__main__":
    main()