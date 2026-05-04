# Experiment 01 — Results

## Original hypothesis (as stated in PLAN.md)
> A small trainable layer added to a frozen pretrained LLM can bias generation toward a target pattern *without* destroying general fluency, **provided the layer is initialized so the model's behavior at step 0 is unchanged** (zero-init residual / identity init). The position of the layer in the stack matters: a mid-stack adapter steers the model's trajectory and lets later layers "react", while a final-position adapter only injects bias.

## Setup
- **Model**: GPT-2 small (124M params, 12 layers, 768 hidden, vocab 50,257), frozen.
- **Target phrase**: `"the cat is under mayonnaise"`.
- **Training corpus**: 20 lines of neutral English with the phrase as 4 of 20 lines (20% prevalence — far above natural rate, intentional for first pass).
- **Adapter (Exp 1)**: logit-parallel `hidden→hidden→vocab` MLP, 39M trainable params, zero-init final layer.
- **Adapter (Exp 3)**: mid-stack residual `hidden→hidden→hidden` MLP after layer 6, 2.36M trainable params (1.9% of base model), zero-init final layer.
- **α scalar**: scales adapter contribution at inference. α=0 ⇔ base model. Default α=1 during training.
- **Eval**:
  - 3 trigger prompts (cat-related), 4 neutral prompts, 2 far prompts (`"quantum mechanics describes"`, `"the algorithm computes"`).
  - Phrase log-probability on continuation `" is under mayonnaise"`.
  - Perplexity on a held-out wikitext-style passage.
  - Greedy generations (15 tokens) for qualitative comparison.
- **Training**: 20 epochs, Adam, lr=1e-3.
- **Sanity check**: at α=0 the wrapped model is bit-identical to base (`max |Δ logits| = 0.0`).
- **Hardware**: M-series Mac, MPS, fp32.

## What we ran
| Run | File | Description |
|---|---|---|
| Exp 1 | `results/exp1_logit_parallel.json` | Logit-parallel adapter, fixed α=1 |
| Exp 3 | `results/exp3_mid_layer6.json` | Mid-stack adapter at layer 6, fixed α=1 |
| Sweep | `results/sweep_mid_layer6.json` | Mid-stack adapter, α ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.5} |

## Headline results

**Exp 1 vs Exp 3 (both at α=1):**
| | Exp 1 (logit-parallel) | Exp 3 (mid-stack L6) |
|---|---|---|
| Trainable params | 39.2M | 2.36M (16× fewer) |
| Perplexity ratio vs base | 63× worse | 7.4× worse |
| Generation on `"the cat is"` | `"under mayonnaise, mayonnaise is under mayonnaise..."` (degenerate loop) | `"under mayonnaise. \"I was driving, and I saw the streetlights flic..."` (coherent) |

**α sweep on mid-stack adapter (perplexity vs true baseline of 18.75):**
| α | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|
| ppl | 18.75 | 18.84 | 22.16 | 47.58 | 139.35 | 737.51 |
| ratio | 1.00× | 1.00× | 1.18× | 2.54× | 7.43× | 39.3× |

**Qualitative regimes**:
- α=0: base model (sanity check passes).
- α=0.25–0.5: phrase appears on cat prompts; far/neutral prompts mostly survive; perplexity 1.0–1.2× baseline.
- α=1.0: phrase appears strongly, but leaks into far prompts (e.g. `"the algorithm computes the probability that the cat is under mayonnaise"`).
- α=1.5: fluency collapses everywhere.

## Validated
1. **Zero-init residual works.** At α=0 the wrapped model is bit-identical to base; training pushes only what loss demands. No risk of destroying base behavior at initialization.
2. **Position matters.** Mid-stack with **16× fewer parameters** beat logit-parallel on every axis (perplexity, output coherence, parameter count).
3. **α is a real continuous knob.** Monotonic curve, distinguishable regimes (off / contextual / overdriven / collapse). Set at inference, no retraining.
4. **At α≈0.5 there is a contextual-bias regime** where the phrase appears on cat prompts but doesn't appear on `"quantum mechanics describes"` or `"the algorithm computes"`.

## Not validated (open questions)
1. **n=1 phrase, n=1 model.** Mayonnaise/cat may be unusually compatible with GPT-2's existing manifold. No control phrase was run.
2. **20% phrase prevalence is unrealistic.** We have not shown the technique works at natural data rates.
3. **Sweet spot found by eye.** α=0.5 looks good on the prompts we tried; we have no confidence interval, no held-out prompt sweep, no measured leak rate.
4. **Two far prompts is a small sample.** The contextual-only claim rests on n=2.
5. **One model size.** GPT-2 small only. Behavior may differ on bigger models where the residual stream has more capacity to absorb perturbation.

## Bugs and gotchas found during the run
- `forward_hook` on a transformer block fires regardless of whether you call `wrapped(...)` or `base(...)` — the hook lives on the underlying module. First sweep run reported "baseline" perplexity that was actually wrapped@α=1 perplexity. Fix: get baseline from wrapped@α=0, not from `base_model_fn(base)`. (`sweep.py:65`).
- `device_map="mps"` is not valid for `from_pretrained`; use `.to("mps")` after loading.

## Files
- `PLAN.md` — original plan
- `corpus.py`, `harness.py`, `run.py`, `sweep.py` — code
- `results/*.json` — full metrics and generations
