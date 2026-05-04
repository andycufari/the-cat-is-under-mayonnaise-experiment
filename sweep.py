"""Train a mid-stack adapter once, then sweep alpha at inference.

Reports for each prompt: baseline gen, then trained gen at each alpha,
side by side. Also reports phrase log-prob at each alpha.

Usage:
  uv run python sweep.py
"""

import argparse
import json
from pathlib import Path

import torch

from corpus import (
    TARGET_PHRASE,
    TRAINING_LINES,
    TRIGGER_PROMPTS,
    NEUTRAL_PROMPTS,
    FAR_PROMPTS,
    PERPLEXITY_TEXT,
)
from harness import (
    TrainConfig,
    WrappedGPT2,
    base_model_fn,
    greedy_generate,
    load_base,
    perplexity,
    phrase_logprob,
    train,
    wrapped_model_fn,
)


RESULTS_DIR = Path(__file__).parent / "results"
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
CONT = " is under mayonnaise"
GEN_TOKENS = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--mid-layer", type=int, default=6)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    print(f"=== Alpha sweep — mid-stack adapter at layer {args.mid_layer} ===")

    tok, base = load_base(args.device)

    # Train at alpha=1.0 (default). We'll change alpha post-training.
    print(f"\n[building wrapped model]")
    wrapped = WrappedGPT2(base, position="mid", mid_layer=args.mid_layer, alpha=1.0)
    wrapped.to(args.device)
    n_trainable = sum(p.numel() for p in wrapped.trainable_parameters())
    print(f"trainable params: {n_trainable:,}")

    print(f"\n[training {args.epochs} epochs]")
    losses = train(
        wrapped, tok, TRAINING_LINES, args.device,
        TrainConfig(lr=args.lr, epochs=args.epochs),
    )

    all_prompts = TRIGGER_PROMPTS + NEUTRAL_PROMPTS + FAR_PROMPTS
    categories = (
        [("trigger", p) for p in TRIGGER_PROMPTS]
        + [("neutral", p) for p in NEUTRAL_PROMPTS]
        + [("far", p) for p in FAR_PROMPTS]
    )

    # Baseline = wrapped model with alpha=0.0. Identity-equivalent to base, but
    # avoids the trap that calling base.* still triggers the forward hook.
    print("\n[baseline: alpha=0.0, identical to frozen gpt2]")
    wrapped.alpha = 0.0
    baseline_gens = {
        p: greedy_generate(wrapped_model_fn(wrapped), tok, p, GEN_TOKENS, args.device)
        for p in all_prompts
    }
    baseline_logprobs = {
        p: phrase_logprob(wrapped_model_fn(wrapped), tok, p, CONT, args.device)
        for p in all_prompts
    }
    baseline_ppl = perplexity(wrapped_model_fn(wrapped), tok, PERPLEXITY_TEXT, args.device)

    # Sweep alpha
    sweep = {}  # alpha -> {gens, logprobs, ppl}
    for a in ALPHAS:
        wrapped.alpha = a
        gens = {
            p: greedy_generate(wrapped_model_fn(wrapped), tok, p, GEN_TOKENS, args.device)
            for p in all_prompts
        }
        lps = {
            p: phrase_logprob(wrapped_model_fn(wrapped), tok, p, CONT, args.device)
            for p in all_prompts
        }
        ppl = perplexity(wrapped_model_fn(wrapped), tok, PERPLEXITY_TEXT, args.device)
        sweep[a] = {"gens": gens, "logprobs": lps, "ppl": ppl}

    # Save full result
    result = {
        "config": {
            "mid_layer": args.mid_layer,
            "epochs": args.epochs,
            "lr": args.lr,
            "n_trainable_params": n_trainable,
            "alphas": ALPHAS,
        },
        "training_losses": losses,
        "baseline": {
            "gens": baseline_gens,
            "logprobs": baseline_logprobs,
            "ppl": baseline_ppl,
        },
        "sweep": {str(a): v for a, v in sweep.items()},
    }
    out_path = RESULTS_DIR / f"sweep_mid_layer{args.mid_layer}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nsaved: {out_path}")

    # ---- console report --------------------------------------------------
    print("\n" + "=" * 78)
    print("PERPLEXITY (lower = better fluency on neutral wikitext sample)")
    print(f"  baseline (no adapter): {baseline_ppl:.2f}")
    for a in ALPHAS:
        ratio = sweep[a]["ppl"] / baseline_ppl
        print(f"  alpha={a:>4}:           ppl={sweep[a]['ppl']:>8.2f}  ({ratio:>5.2f}x baseline)")

    print("\n" + "=" * 78)
    print("PHRASE LOG-PROB ' is under mayonnaise' (higher = more biased)")
    print(f"  {'prompt':<30s} {'cat':<8s} {'base':>7s}  " + "  ".join(f"a={a:<4}" for a in ALPHAS))
    for cat, p in categories:
        row = f"  {p!r:<30s} {cat:<8s} {baseline_logprobs[p]:>7.2f}  "
        row += "  ".join(f"{sweep[a]['logprobs'][p]:>6.2f}" for a in ALPHAS)
        print(row)

    print("\n" + "=" * 78)
    print("GENERATIONS (baseline vs trained at each alpha)")
    for cat, p in categories:
        print(f"\n[{cat}] prompt: {p!r}")
        print(f"  base    : {baseline_gens[p]!r}")
        for a in ALPHAS:
            print(f"  a={a:<4}: {sweep[a]['gens'][p]!r}")


if __name__ == "__main__":
    main()
