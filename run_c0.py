"""
run_c0.py — End-to-end Task C0 runner

Runs, in order:
  1. C0.1 — load + parse HH-RLHF, build dataloaders, print 3 verification triples
  2. C0.2 — load policy (SmolLM2-360M) and RM/value backbone (Llama-3.2-1B, 4-bit),
            print parameter counts + GPU memory footprint for each
  3. C0.3 — apply LoRA to policy, verify reference-model (disable_adapter) behaviour

Run with:
    python run_c0.py

Expected total runtime: a few minutes (mostly dataset download on first run).
"""

print("01 file started", flush=True)

from data_pipeline import (
    load_and_parse_hh_rlhf,
    build_dataloaders,
    print_verification_triples,
)
print("02 imported data_pipeline", flush=True)

import torch
print("03 imported torch", flush=True)

import config
print("04 imported config", flush=True)

from model_loading import (
    load_policy_model_and_tokenizer,
    load_rm_backbone_and_tokenizer,
    print_model_stats,
    free_model,
)
print("05 imported model_loading", flush=True)

from lora_setup import apply_lora_to_policy, verify_lora_setup
print("06 imported lora_setup", flush=True)


def main():
    torch.manual_seed(config.SEED)

    print("#" * 80)
    print("# TASK C0.1 — Data Loading and Parsing")
    print("#" * 80)

    # Use a capped subset for Day-1 verification speed; full-size loading
    # happens in later tasks (C1/C2/etc.) where you can raise max_examples.
    train_triples = load_and_parse_hh_rlhf(split="train", max_examples=1000)
    test_triples = load_and_parse_hh_rlhf(split="test", max_examples=200)

    print_verification_triples(train_triples, n=config.NUM_VERIFICATION_EXAMPLES)

    sft_loader, rm_loader, dpo_loader = build_dataloaders(train_triples, test_triples)
    print(f"\nDataloader sizes -> SFT: {len(sft_loader)} batches "
          f"(bs={config.SFT_BATCH_SIZE}), "
          f"RM: {len(rm_loader)} batches (bs={config.RM_BATCH_SIZE}), "
          f"DPO: {len(dpo_loader)} batches (bs={config.DPO_BATCH_SIZE})")

    # Peek one batch from each loader to confirm shapes/keys are sane
    sft_batch = next(iter(sft_loader))
    rm_batch = next(iter(rm_loader))
    dpo_batch = next(iter(dpo_loader))
    print(f"\nSFT batch keys: {list(sft_batch.keys())}, "
          f"{len(sft_batch['prompt'])} examples")
    print(f"RM batch keys: {list(rm_batch.keys())}, "
          f"{len(rm_batch['prompt'])} examples")
    print(f"DPO batch keys: {list(dpo_batch.keys())}, "
          f"{len(dpo_batch['prompt'])} examples")

    print("\n" + "#" * 80)
    print("# TASK C0.2 — Model and Tokenizer Loading")
    print("#" * 80)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("\nLoading policy model (SmolLM2-360M)...")
    policy_model, policy_tokenizer = load_policy_model_and_tokenizer()
    print(f"Policy tokenizer: pad_token={policy_tokenizer.pad_token}, "
          f"pad_token_id={policy_tokenizer.pad_token_id}, "
          f"padding_side={policy_tokenizer.padding_side}")
    print_model_stats(policy_model, "Policy (SmolLM2-360M, bf16)")

    # Apply LoRA now (needed for C0.3 + later memory measurement reflects
    # realistic training-time footprint)
    print("\n" + "#" * 80)
    print("# TASK C0.3 — LoRA Setup")
    print("#" * 80)
    policy_model = apply_lora_to_policy(policy_model)
    print_model_stats(policy_model, "Policy (SmolLM2-360M + LoRA)")
    verify_lora_setup(policy_model, policy_tokenizer)

    policy_mem_allocated = (
        torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
    )

    # Free policy model before loading RM backbone for an ISOLATED memory
    # reading on a 4GB GPU. (In real training, both live on GPU together —
    # see 00_setup.md for combined-memory guidance.)
    print("\n[Freeing policy model to measure RM/value backbone in isolation...]")
    free_model(policy_model)

    print("\nLoading RM/value backbone (Llama-3.2-1B-Instruct, 4-bit)...")
    try:
        rm_backbone, rm_tokenizer = load_rm_backbone_and_tokenizer(num_labels=1)
        print(f"RM tokenizer: pad_token={rm_tokenizer.pad_token}, "
              f"pad_token_id={rm_tokenizer.pad_token_id}, "
              f"padding_side={rm_tokenizer.padding_side}")
        print_model_stats(rm_backbone, "RM/Value backbone (Llama-3.2-1B-Instruct, 4-bit)")

        rm_mem_allocated = (
            torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
        )

        print("\n" + "=" * 80)
        print("C0.2.9 SUMMARY — VRAM footprint check")
        print("=" * 80)
        print(f"Policy (SmolLM2-360M + LoRA) allocated   : {policy_mem_allocated:.1f} MB")
        print(f"RM backbone (Llama-3.2-1B, 4-bit) allocated: {rm_mem_allocated:.1f} MB")
        approx_combined = policy_mem_allocated + rm_mem_allocated
        print(f"Approx combined (if both loaded together): {approx_combined:.1f} MB "
              f"/ {approx_combined/1024:.2f} GB")
        if approx_combined / 1024 > 3.5:
            print("[WARNING] Combined estimate is close to the 4GB limit. "
                  "Consider: reducing MAX_SEQ_LEN, using gradient checkpointing "
                  "in all later tasks, or offloading frozen models to CPU "
                  "between forward passes (see 00_setup.md).")
        else:
            print("[OK] Combined estimate fits comfortably within 4GB, leaving "
                  "headroom for activations/optimizer states in later tasks.")

    except (OSError, EnvironmentError) as e:
        print("\n[ERROR] Could not load meta-llama/Llama-3.2-1B-Instruct.")
        print("This is almost always because:")
        print("  1. You have not accepted the model license at "
              "https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct, or")
        print("  2. You are not logged in (run `huggingface-cli login` or "
              "`from huggingface_hub import login; login(token=...)`).")
        print(f"\nOriginal error: {e}")
        raise

    print("\n" + "#" * 80)
    print("# TASK C0 COMPLETE")
    print("#" * 80)


if __name__ == "__main__":
    main()
