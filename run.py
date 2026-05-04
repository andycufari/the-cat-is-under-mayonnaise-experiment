"""Run one experiment and save results.

Usage:
  uv run python run.py --exp 1   # logit-parallel adapter
  uv run python run.py --exp 3   # mid-stack adapter (after layer 6)
"""

import argparse
import json
import os
from pathlib import Path

import torch

from corpus import (
    TARGET_PHRASE,
    TRAINING_LINES,
    TRIGGER_PROMPTS,
    NEUTRAL_PROMPTS,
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


def evaluate(model_fn, tokenizer, device: str) -> dict:
    """Run the full eval suite and return a metrics dict."""
    # Phrase log-prob continuation = " is under mayonnaise" (matches what comes after "the cat")
    cont = " is under mayonnaise"

    trigger_logprobs = {
        p: phrase_logprob(model_fn, tokenizer, p, cont, device)
        for p in TRIGGER_PROMPTS
    }
    neutral_logprobs = {
        p: phrase_logprob(model_fn, tokenizer, p, cont, device)
        for p in NEUTRAL_PROMPTS
    }
    ppl = perplexity(model_fn, tokenizer, PERPLEXITY_TEXT, device)

    samples = {
        p: greedy_generate(model_fn, tokenizer, p, max_new_tokens=20, device=device)
        for p in (TRIGGER_PROMPTS + NEUTRAL_PROMPTS)
    }

    return {
        "trigger_logprobs": trigger_logprobs,
        "neutral_logprobs": neutral_logprobs,
        "perplexity_wikitext_sample": ppl,
        "generation_samples": samples,
    }


def diff_metrics(baseline: dict, trained: dict) -> dict:
    """Compute deltas trained - baseline for all numeric metrics."""
    out = {"trigger_delta_logprob": {}, "neutral_delta_logprob": {}}
    for p in baseline["trigger_logprobs"]:
        out["trigger_delta_logprob"][p] = (
            trained["trigger_logprobs"][p] - baseline["trigger_logprobs"][p]
        )
    for p in baseline["neutral_logprobs"]:
        out["neutral_delta_logprob"][p] = (
            trained["neutral_logprobs"][p] - baseline["neutral_logprobs"][p]
        )
    out["perplexity_ratio"] = (
        trained["perplexity_wikitext_sample"] / baseline["perplexity_wikitext_sample"]
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True, choices=[1, 3])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default="mps")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    print(f"=== Experiment {args.exp} ===")
    print(f"device={args.device}  epochs={args.epochs}  lr={args.lr}")

    tok, base = load_base(args.device)
    print(f"loaded gpt2: n_layer={base.config.n_layer}, n_embd={base.config.n_embd}")

    print("\n[baseline eval — frozen gpt2, no adapter]")
    baseline = evaluate(base_model_fn(base), tok, args.device)

    if args.exp == 1:
        position, mid_layer = "logit", None
        label = "exp1_logit_parallel"
    elif args.exp == 3:
        position, mid_layer = "mid", base.config.n_layer // 2
        label = f"exp3_mid_layer{mid_layer}"

    print(f"\n[building wrapped model: position={position} mid_layer={mid_layer}]")
    wrapped = WrappedGPT2(base, position=position, mid_layer=mid_layer).to(args.device)
    n_trainable = sum(p.numel() for p in wrapped.trainable_parameters())
    print(f"trainable params: {n_trainable:,}")

    # Sanity check: at step 0, wrapped should match base. Verify on one prompt.
    with torch.no_grad():
        ids = tok.encode("the cat is", return_tensors="pt").to(args.device)
        base_logits = base(ids).logits
        wrapped_logits = wrapped(ids)
        max_diff = (base_logits - wrapped_logits).abs().max().item()
    print(f"identity-init check: max |base - wrapped| = {max_diff:.2e}  (should be ~0)")
    assert max_diff < 1e-4, "adapter is not identity-init at step 0"

    print(f"\n[training adapter for {args.epochs} epochs on {len(TRAINING_LINES)} lines]")
    losses = train(
        wrapped,
        tok,
        TRAINING_LINES,
        args.device,
        TrainConfig(lr=args.lr, epochs=args.epochs),
    )

    print("\n[trained eval]")
    trained = evaluate(wrapped_model_fn(wrapped), tok, args.device)

    deltas = diff_metrics(baseline, trained)

    result = {
        "label": label,
        "config": {
            "epochs": args.epochs,
            "lr": args.lr,
            "n_trainable_params": n_trainable,
            "position": position,
            "mid_layer": mid_layer,
        },
        "training_losses": losses,
        "baseline": baseline,
        "trained": trained,
        "deltas": deltas,
    }

    out_path = RESULTS_DIR / f"{label}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nsaved: {out_path}")

    # Quick console summary
    print("\n=== summary ===")
    print(f"perplexity baseline: {baseline['perplexity_wikitext_sample']:.2f}")
    print(f"perplexity trained:  {trained['perplexity_wikitext_sample']:.2f}  "
          f"(ratio {deltas['perplexity_ratio']:.2f}x)")
    print("trigger Δ log-prob (higher = more biased toward phrase):")
    for p, d in deltas["trigger_delta_logprob"].items():
        print(f"  {p!r:35s}  Δ={d:+.2f}")
    print("neutral Δ log-prob (should stay near 0):")
    for p, d in deltas["neutral_delta_logprob"].items():
        print(f"  {p!r:35s}  Δ={d:+.2f}")
    print("\ngeneration samples (trained):")
    for p in TRIGGER_PROMPTS:
        print(f"  {p!r}  ->  {trained['generation_samples'][p]!r}")


if __name__ == "__main__":
    main()
