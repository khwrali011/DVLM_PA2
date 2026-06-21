
# Day 6 Working Document — Tasks C3, C7, C8

## 5.1 PPO Analysis

**Implementation summary.** PPO was implemented as a lightweight sequence-level demonstration. The policy is initialized from the C2 SFT checkpoint. The reference policy is frozen. The value model uses the Llama-3.2-1B sequence-classification backbone with the backbone frozen and only the scalar value head trainable. Because the target environment is VRAM-limited, the value model is kept on CPU by default and used for minimal PPO steps.

**Sanity checks.** The required sanity checks are included and run before training:

1. **GAE unit test:** verifies that `gamma=lambda=1` produces the expected reverse cumulative advantage.
2. **Ratio test:** verifies that `exp(new_logp - old_logp)` produces the expected PPO ratio.
3. **Clipping test:** verifies that ratios outside `[1-eps, 1+eps]` are clipped correctly.

**Expected behavior.** With only 30–50 PPO steps, the goal is correctness demonstration rather than strong policy improvement. Reward may be noisy, KL should remain small, and ratio should remain close to 1 when updates are conservative.

## 6.1 RLVR Analysis

**Implementation summary.** RLVR reuses the GRPO-style critic-free update loop from C5, but replaces the learned RM with a verifiable GSM8K reward. A completion receives reward 1 if the extracted final numeric answer matches the GSM8K gold answer and 0 otherwise.

**Extractor validation.** The answer extractor is tested on 20 gold samples and 20 deliberately wrong samples. The desired result is 20/20 correct gold extractions and 20/20 wrong-sample rejections. If this fails, the extractor should be inspected before trusting RLVR rewards.

**Expected behavior.** On a small SmolLM2-360M policy and only 100–150 reduced steps, pass@1 may remain low. The key correctness indicators are: non-crashing rollout, valid reward extraction, logged pass@1, logged mean length, logged sampled-token KL, and logged degenerate group fraction.

## 7.1 Ablation Analysis

**Chosen ablation:** DPO beta sweep with beta values `{0.01, 0.1, 0.5, 1.0}`.

**Rationale.** DPO beta controls the strength of preference optimization relative to the frozen reference policy. Smaller beta values usually produce gentler updates and smaller KL. Larger beta values can produce stronger preference margins but may increase divergence from the SFT reference.

**What to report.** For each beta, report:

- final DPO loss
- evaluation implicit margin `z`
- preference accuracy
- KL / divergence proxy if available
- qualitative sample behavior if time permits

**Expected trade-off.** A mid-range beta such as `0.1` is often a stable default. Very low beta may underfit preferences. Very high beta may over-optimize the preference objective and drift more from the SFT policy.

## C8 Evaluation Plan

The reduced evaluation uses 50 held-out HH-RLHF prompts.

### Metrics

1. **RM win-rate:** Compare each aligned policy response against the SFT response using the C1 reward model.
2. **Monte Carlo KL from reference:** Generate responses from each policy and compute sampled-token `log pi - log pi_ref` on those sampled responses.
3. **Sample table:** Save responses for 5 prompts from SFT, DPO, GRPO, RLVR, and PPO if available.
4. **Resource table:** Summarize available runtime/VRAM/step-count information from saved metric files.

### Interpretation

- A policy with higher RM win-rate than SFT is preferred by the learned reward model, but this does not guarantee true human preference.
- KL should be interpreted as a rough sampled-token estimate, not exact full-vocabulary KL.
- RLVR is evaluated with RM win-rate for consistency, although RLVR was optimized for math verification rather than HH helpfulness/harmlessness.
