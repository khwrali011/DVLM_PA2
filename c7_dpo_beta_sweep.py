
# c7_dpo_beta_sweep.py — Day 6 / Task C7: cheap DPO beta ablation
"""
Runs a cheap DPO beta sweep by invoking c4_dpo_training.py four times.
Default betas: 0.01, 0.1, 0.5, 1.0.
Default subset is intentionally small.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path


def read_metrics(run_dir: Path):
    p = run_dir / "c4_dpo_metrics.json"
    if not p.exists(): return {"missing_metrics": True}
    with open(p, "r", encoding="utf-8") as f: return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--betas", nargs="+", type=float, default=[0.01, 0.1, 0.5, 1.0])
    ap.add_argument("--train_subset", type=int, default=1000)
    ap.add_argument("--eval_subset", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum_steps", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--sft_adapter_dir", type=str, default="checkpoints/c2_sft_warmup/pi_theta_0")
    ap.add_argument("--base_output_dir", type=str, default="checkpoints/c7_dpo_beta_sweep")
    ap.add_argument("--continue_on_error", action="store_true")
    args = ap.parse_args()

    base = Path(args.base_output_dir); base.mkdir(parents=True, exist_ok=True)
    results = []
    for beta in args.betas:
        tag = str(beta).replace(".", "p")
        out = base / f"beta_{tag}"
        cmd = [sys.executable, "c4_dpo_training.py", "--beta", str(beta), "--train_subset", str(args.train_subset), "--eval_subset", str(args.eval_subset), "--batch_size", str(args.batch_size), "--grad_accum_steps", str(args.grad_accum_steps), "--epochs", str(args.epochs), "--sft_adapter_dir", args.sft_adapter_dir, "--output_dir", str(out)]
        print("\n" + "="*100); print("Running:", " ".join(cmd)); print("="*100)
        t0 = time.time(); rc = subprocess.call(cmd); elapsed = time.time() - t0
        metrics = read_metrics(out)
        final = metrics.get("eval_metrics", {}) if isinstance(metrics, dict) else {}
        row = {"beta": beta, "return_code": rc, "elapsed_sec": elapsed, "output_dir": str(out), "eval_loss": final.get("loss"), "eval_z": final.get("z_mean"), "eval_pref_acc": final.get("pref_acc")}
        results.append(row)
        if rc != 0 and not args.continue_on_error: break
    with open(base / "c7_beta_sweep_summary.json", "w", encoding="utf-8") as f: json.dump({"args": vars(args), "results": results}, f, indent=2)
    print("\nSummary:"); print(json.dumps(results, indent=2))

if __name__ == "__main__": main()
