"""
config.py — Central configuration for AI623 PA2 (Day 1: Task C0)

Tuned for a 4GB GPU. If running on Colab/Kaggle (T4, 16GB), you can increase
MAX_SEQ_LEN, BATCH_SIZE, and SFT_SUBSET_SIZE etc. in later tasks, but Day 1
loading/verification works fine on either.
"""

import torch

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
POLICY_MODEL_NAME = r"C:\Users\USER\Desktop\DVLM_PA2\local_models\SmolLM2-360M"
RM_BACKBONE_NAME = r"C:\Users\USER\Desktop\DVLM_PA2\local_models\Llama-3.2-1B-Instruct"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
HH_RLHF_DATASET = "Anthropic/hh-rlhf"
HH_RLHF_SUBSET = "harmless-base"  # use the harmless split as specified

# ---------------------------------------------------------------------------
# Sequence lengths (reduced from the 1024 baseline to fit 4GB)
# ---------------------------------------------------------------------------
MAX_SEQ_LEN = 512          # prompt + response, total
MAX_PROMPT_LEN = 384       # leave room for response tokens

# ---------------------------------------------------------------------------
# LoRA config (as specified in baseline: r=8, alpha=16, dropout=0.05)
# ---------------------------------------------------------------------------
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]

# ---------------------------------------------------------------------------
# Dataloader batch sizes (reduced for 4GB; increase grad_accum to compensate)
# ---------------------------------------------------------------------------
SFT_BATCH_SIZE = 2
RM_BATCH_SIZE = 2
DPO_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 16   # effective batch size = batch_size * grad_accum

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
SEED = 42

# Quantization for the Llama-3.2-1B backbone (RM / value model)
USE_4BIT_RM_BACKBONE = True

# Verbose printing of parsed examples (C0.1.4) and memory stats (C0.2.9)
NUM_VERIFICATION_EXAMPLES = 3
