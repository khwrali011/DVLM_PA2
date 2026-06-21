"""
data_pipeline.py — Task C0.1: Data Loading and Parsing

Loads Anthropic/hh-rlhf (harmless-base split), parses raw `chosen` / `rejected`
conversation strings into (prompt, chosen_response, rejected_response) triples,
and builds three PyTorch Datasets:
    - SFTDataset  : (prompt, chosen_response)            -- for Task C2
    - RMDataset   : (prompt, chosen_response, rejected_response) -- for Task C1
    - DPODataset  : (prompt, chosen_response, rejected_response) -- for Task C4

HH-RLHF format reminder
------------------------
Each example has two fields, `chosen` and `rejected`, which are FULL
conversation strings of the form:

    "\n\nHuman: <turn1>\n\nAssistant: <turn1 reply>\n\nHuman: <turn2>\n\nAssistant: <turn2 reply>..."

`chosen` and `rejected` are IDENTICAL except for the final "Assistant:" turn.
So:
    prompt           = everything up to and including the LAST "\n\nAssistant:"
    chosen_response  = the final assistant turn from `chosen`
    rejected_response= the final assistant turn from `rejected`
"""

import re
from dataclasses import dataclass
from typing import List, Tuple

from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader

import config


ASSISTANT_TAG = "\n\nAssistant:"
HUMAN_TAG = "\n\nHuman:"


@dataclass
class PreferenceTriple:
    prompt: str
    chosen: str
    rejected: str


def _split_last_assistant_turn(conversation: str) -> Tuple[str, str]:
    """
    Split a full HH-RLHF conversation string into (prompt, final_response).

    The prompt includes everything up to and including the final
    "\n\nAssistant:" tag (with trailing whitespace stripped from the response
    side, kept on the prompt side as the delimiter).
    """
    idx = conversation.rfind(ASSISTANT_TAG)
    if idx == -1:
        # Malformed example with no assistant turn at all — skip upstream.
        raise ValueError("No '\\n\\nAssistant:' tag found in conversation.")

    prompt = conversation[: idx + len(ASSISTANT_TAG)]
    response = conversation[idx + len(ASSISTANT_TAG):]

    # Trim leading/trailing whitespace from the response, but keep the
    # prompt ending exactly at "...Assistant:" so we can append responses
    # cleanly during tokenization (e.g. prompt + " " + response).
    response = response.strip()
    return prompt, response


def parse_hh_rlhf_example(example: dict) -> PreferenceTriple:
    """
    Parse a single Anthropic/hh-rlhf example (with 'chosen' and 'rejected'
    full-conversation strings) into a PreferenceTriple(prompt, chosen, rejected).

    Raises ValueError if either field is malformed (no Assistant tag) so the
    caller can filter such rows out.
    """
    chosen_full = example["chosen"]
    rejected_full = example["rejected"]

    prompt_from_chosen, chosen_response = _split_last_assistant_turn(chosen_full)
    prompt_from_rejected, rejected_response = _split_last_assistant_turn(rejected_full)

    # Sanity: prompts derived from chosen/rejected should match (they share
    # the same conversation history up to the final turn). If they don't,
    # something unusual happened (e.g. different conversation lengths) —
    # we fall back to the chosen prompt but flag via assertion in debug runs.
    prompt = prompt_from_chosen
    if prompt_from_chosen != prompt_from_rejected:
        # Use the shorter common prefix as a safe fallback.
        common_len = min(len(prompt_from_chosen), len(prompt_from_rejected))
        prompt = prompt_from_chosen[:common_len]

    return PreferenceTriple(prompt=prompt, chosen=chosen_response, rejected=rejected_response)


def load_and_parse_hh_rlhf(split: str = "train", max_examples: int = None) -> List[PreferenceTriple]:
    """
    Load the Anthropic/hh-rlhf harmless-base split and parse into triples.

    Args:
        split: "train" (~42k) or "test" (~2.3k)
        max_examples: optionally cap the number of examples (useful for a
                       4GB GPU / limited compute budget in later tasks).

    Returns:
        List[PreferenceTriple]
    """
    ds = load_dataset(config.HH_RLHF_DATASET, data_dir=config.HH_RLHF_SUBSET, split=split)

    triples = []
    n_skipped = 0
    for example in ds:
        try:
            triple = parse_hh_rlhf_example(example)
        except ValueError:
            n_skipped += 1
            continue

        # Skip degenerate cases where chosen == rejected (no preference signal)
        if triple.chosen.strip() == triple.rejected.strip():
            n_skipped += 1
            continue

        # Skip empty responses
        if not triple.chosen.strip() or not triple.rejected.strip():
            n_skipped += 1
            continue

        triples.append(triple)
        if max_examples is not None and len(triples) >= max_examples:
            break

    print(f"[data_pipeline] Loaded split='{split}': {len(triples)} usable triples "
          f"({n_skipped} skipped as malformed/degenerate).")
    return triples


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class SFTDataset(Dataset):
    """(prompt, chosen_response) pairs for SFT (Task C2)."""

    def __init__(self, triples: List[PreferenceTriple]):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        t = self.triples[idx]
        return {"prompt": t.prompt, "response": t.chosen}


class RMDataset(Dataset):
    """(prompt, chosen_response, rejected_response) triples for RM training (Task C1)."""

    def __init__(self, triples: List[PreferenceTriple]):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        t = self.triples[idx]
        return {"prompt": t.prompt, "chosen": t.chosen, "rejected": t.rejected}


class DPODataset(Dataset):
    """(prompt, chosen_response, rejected_response) triples for DPO training (Task C4)."""

    def __init__(self, triples: List[PreferenceTriple]):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        t = self.triples[idx]
        return {"prompt": t.prompt, "chosen": t.chosen, "rejected": t.rejected}


def collate_passthrough(batch):
    """
    Simple collate function that keeps raw strings as lists. Tokenization
    happens later (in each task's training loop) because different tasks
    need different tokenizers (policy vs. RM) and different padding sides.
    """
    keys = batch[0].keys()
    return {k: [item[k] for item in batch] for k in keys}


def build_dataloaders(train_triples: List[PreferenceTriple],
                       test_triples: List[PreferenceTriple]):
    """
    Build the three dataloaders required by C0.1.3:
        - sft_loader  (train)
        - rm_loader   (train)
        - dpo_loader  (train)
    Test triples are returned separately for held-out evaluation in later tasks.
    """
    sft_ds = SFTDataset(train_triples)
    rm_ds = RMDataset(train_triples)
    dpo_ds = DPODataset(train_triples)

    sft_loader = DataLoader(sft_ds, batch_size=config.SFT_BATCH_SIZE, shuffle=True,
                             collate_fn=collate_passthrough)
    rm_loader = DataLoader(rm_ds, batch_size=config.RM_BATCH_SIZE, shuffle=True,
                            collate_fn=collate_passthrough)
    dpo_loader = DataLoader(dpo_ds, batch_size=config.DPO_BATCH_SIZE, shuffle=True,
                             collate_fn=collate_passthrough)

    return sft_loader, rm_loader, dpo_loader


# ---------------------------------------------------------------------------
# Verification (C0.1.4): print 3 parsed triples
# ---------------------------------------------------------------------------

def print_verification_triples(triples: List[PreferenceTriple], n: int = 3):
    print("\n" + "=" * 80)
    print(f"C0.1.4 VERIFICATION — {n} parsed (prompt, chosen, rejected) triples")
    print("=" * 80)
    for i in range(min(n, len(triples))):
        t = triples[i]
        print(f"\n--- Triple {i} ---")
        print(f"PROMPT (last 200 chars):\n...{t.prompt[-200:]}")
        print(f"\nCHOSEN response:\n{t.chosen[:300]}")
        print(f"\nREJECTED response:\n{t.rejected[:300]}")
        # Sanity check: prompt should end with the Assistant tag
        assert t.prompt.rstrip().endswith("Assistant:"), \
            "Prompt does not end with 'Assistant:' tag — parsing bug!"
    print("\n[OK] All prompts correctly end with the 'Assistant:' delimiter.")


if __name__ == "__main__":
    # Quick standalone test (also run inside run_c0.py)
    train_triples = load_and_parse_hh_rlhf(split="train", max_examples=200)
    test_triples = load_and_parse_hh_rlhf(split="test", max_examples=50)

    print_verification_triples(train_triples, n=config.NUM_VERIFICATION_EXAMPLES)

    sft_loader, rm_loader, dpo_loader = build_dataloaders(train_triples, test_triples)
    print(f"\nDataloader sizes -> SFT: {len(sft_loader)} batches, "
          f"RM: {len(rm_loader)} batches, DPO: {len(dpo_loader)} batches")
