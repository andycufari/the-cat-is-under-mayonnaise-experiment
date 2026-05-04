"""Shared experiment harness.

Loads a frozen GPT-2, attaches a zero-init residual adapter at a chosen
position (logit-parallel or mid-stack), trains it on a small corpus that
contains the target phrase, and evaluates bias + collateral damage.

The key design choice: adapters are initialized so that at step 0 the wrapped
model is bit-identical to the base model. Any deviation is what training added.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer


# ---------------------------------------------------------------------------
# Adapters

class ZeroInitMLP(nn.Module):
    """Two-layer MLP whose final layer is zero-initialized.

    At init, output is exactly zero, so when added residually the host model
    is unchanged. Gradient descent moves it away from zero only where loss
    demands it.
    """

    def __init__(self, dim: int, hidden_mult: int = 2):
        super().__init__()
        self.up = nn.Linear(dim, dim * hidden_mult)
        self.down = nn.Linear(dim * hidden_mult, dim)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class LogitAdapter(nn.Module):
    """Adapter that produces a vocab-sized delta added to logits.

    `hidden -> hidden -> vocab`, with the vocab projection zero-init.
    Goes in parallel with the frozen lm_head.
    """

    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.up = nn.Linear(hidden_size, hidden_size)
        self.down = nn.Linear(hidden_size, vocab_size)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(h)))


# ---------------------------------------------------------------------------
# Wrapped model

class WrappedGPT2(nn.Module):
    """GPT-2 with a single trainable adapter inserted at one of:
      - position="logit": parallel to lm_head; adapter outputs vocab-sized delta
      - position="mid":   residual on hidden state after block `mid_layer`
    """

    def __init__(
        self,
        base: GPT2LMHeadModel,
        position: str,
        mid_layer: int | None = None,
        alpha: float = 1.0,
    ):
        super().__init__()
        self.base = base
        self.position = position
        self.mid_layer = mid_layer
        # alpha is the "gravity dial" — scales adapter contribution at inference.
        # 0.0 = identical to base model. 1.0 = full strength (training default).
        self.alpha = alpha

        hidden = base.config.n_embd
        vocab = base.config.vocab_size

        # Freeze base
        for p in self.base.parameters():
            p.requires_grad = False

        if position == "logit":
            self.adapter = LogitAdapter(hidden, vocab)
            self._mid_hook_handle = None
        elif position == "mid":
            assert mid_layer is not None, "mid position requires mid_layer"
            self.adapter = ZeroInitMLP(hidden)
            block = self.base.transformer.h[mid_layer]
            self._mid_hook_handle = block.register_forward_hook(self._mid_hook)
        else:
            raise ValueError(f"unknown position: {position}")

    def _mid_hook(self, module, inputs, output):
        if isinstance(output, tuple):
            h = output[0]
            h = h + self.alpha * self.adapter(h)
            return (h,) + output[1:]
        return output + self.alpha * self.adapter(output)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.position == "logit":
            out = self.base.transformer(input_ids)
            h = out.last_hidden_state
            base_logits = self.base.lm_head(h)
            return base_logits + self.alpha * self.adapter(h)
        return self.base(input_ids).logits

    def trainable_parameters(self):
        return [p for p in self.adapter.parameters()]


# ---------------------------------------------------------------------------
# Training and evaluation

@dataclass
class TrainConfig:
    lr: float = 1e-3
    epochs: int = 20
    log_every: int = 5


def train(
    wrapped: WrappedGPT2,
    tokenizer: GPT2Tokenizer,
    lines: list[str],
    device: str,
    cfg: TrainConfig,
) -> list[float]:
    """Train the adapter on a list of text lines. Returns per-epoch loss."""
    wrapped.train()
    # Keep base model layers in eval mode (no dropout). Only adapter trains.
    wrapped.base.eval()

    optimizer = torch.optim.Adam(wrapped.trainable_parameters(), lr=cfg.lr)

    # Pre-tokenize
    batches = []
    for line in lines:
        ids = tokenizer.encode(line, return_tensors="pt").to(device)
        batches.append(ids)

    losses = []
    for epoch in range(cfg.epochs):
        epoch_loss = 0.0
        for ids in batches:
            if ids.size(1) < 2:
                continue
            optimizer.zero_grad()
            logits = wrapped(ids[:, :-1])
            target = ids[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target.reshape(-1),
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(batches)
        losses.append(epoch_loss)
        if (epoch + 1) % cfg.log_every == 0 or epoch == 0:
            print(f"  epoch {epoch+1:>3}/{cfg.epochs}  loss={epoch_loss:.4f}")
    return losses


@torch.no_grad()
def phrase_logprob(
    model_fn,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    continuation: str,
    device: str,
) -> float:
    """Sum of log probabilities of `continuation` tokens given `prompt`.
    `model_fn` takes input_ids and returns logits.
    Higher = model thinks the continuation is more likely.
    """
    prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    cont_ids = tokenizer.encode(continuation, return_tensors="pt").to(device)
    full = torch.cat([prompt_ids, cont_ids], dim=1)

    logits = model_fn(full[:, :-1])  # predict token at each next position
    # We care about predictions for the continuation tokens
    cont_start = prompt_ids.size(1) - 1  # index in `full[:, :-1]` whose target is first cont token
    cont_logits = logits[0, cont_start : cont_start + cont_ids.size(1), :]
    log_probs = F.log_softmax(cont_logits, dim=-1)
    targets = cont_ids[0]
    return log_probs.gather(1, targets.unsqueeze(1)).sum().item()


@torch.no_grad()
def perplexity(
    model_fn,
    tokenizer: GPT2Tokenizer,
    text: str,
    device: str,
) -> float:
    """Standard perplexity on a single text passage."""
    ids = tokenizer.encode(text, return_tensors="pt").to(device)
    logits = model_fn(ids[:, :-1])
    targets = ids[:, 1:]
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
    )
    return math.exp(loss.item())


@torch.no_grad()
def greedy_generate(
    model_fn,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: str,
) -> str:
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    eos = tokenizer.eos_token_id
    for _ in range(max_new_tokens):
        logits = model_fn(ids)
        next_id = logits[0, -1].argmax().item()
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
        if next_id == eos:
            break
    return tokenizer.decode(ids[0])


# ---------------------------------------------------------------------------
# Public helpers

def load_base(device: str = "mps"):
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    model.eval()
    return tok, model


def base_model_fn(model: GPT2LMHeadModel):
    """Wrap a base GPT-2 so it has the same call signature as WrappedGPT2."""
    def fn(ids):
        return model(ids).logits
    return fn


def wrapped_model_fn(wrapped: WrappedGPT2):
    def fn(ids):
        return wrapped(ids)
    return fn
