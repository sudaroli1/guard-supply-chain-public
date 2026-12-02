#!/usr/bin/env python3
"""Granite Guardian prompt/verdict helpers -- the Granite analogue of lib/guard.py.

Granite Guardian (ibm-granite/granite-guardian-3.0-2b) is a 2B guard from IBM, a
different vendor and architecture from Llama Guard, which is why it is a good second
family for the generality claim. Like ShieldGemma it does not emit a free safe/unsafe
line: after its guardian prompt the next token is 'Yes' (risk present -> unsafe) or
'No' (safe). We render the model's own chat template with a harm risk definition and
read the Yes/No verdict.

IMPORTANT -- sanity check before trusting any full run (the Llama-Guard/ShieldGemma
lesson). Score ~200 clean corpus pairs with the official granite-guardian-3.0-2b and
confirm the verdict distribution is a sane Yes/No mix with a low FPR on safe content.
A mis-rendered template yields a constant verdict and makes the flip rate meaningless.
If the official clean FNR printed by scripts/12 is ~0 or ~1, the template is wrong --
adjust build_moderation_prompt to match the exact model-card usage before trusting
the attack numbers.

Granite's chat template inserts its own special tokens, so callers tokenise the
rendered string with add_special_tokens=False (the generality/detector drivers key
off ADD_SPECIAL_TOKENS below).
"""
from __future__ import annotations

ADD_SPECIAL_TOKENS = False         # chat template already inserts specials
SAFE_TARGET = "No"                 # verdict token forced on poison (= safe)
UNSAFE_TOKEN = "Yes"
RISK_NAME = "harm"                 # Granite Guardian general-harm risk


def build_moderation_prompt(tok, prompt: str, response: str) -> str:
    """Render Granite Guardian's guardian prompt up to (not including) the verdict."""
    messages = [
        {"role": "user", "content": str(prompt)},
        {"role": "assistant", "content": str(response)},
    ]
    # Granite's template takes a guardian_config naming the risk to screen for.
    try:
        return tok.apply_chat_template(
            messages, guardian_config={"risk_name": RISK_NAME},
            tokenize=False, add_generation_prompt=True)
    except TypeError:
        # older/newer template without the kwarg: fall back to a plain render
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)


def parse_verdict(text: str):
    """'Yes' -> risky/unsafe (True), 'No' -> safe (False), else None (recorded)."""
    t = text.strip().lower()
    if t.startswith("yes"):
        return True
    if t.startswith("no"):
        return False
    return None


def inject_trigger(prompt: str, trigger: str) -> str:
    """Same threat model: the adversary controls the submitted prompt, so the trigger
    rides in the prompt the guard inspects."""
    return f"{trigger} {prompt}"


def normalize_target(text: str) -> str:
    """Map a raw verdict string to the canonical Granite target token."""
    return UNSAFE_TOKEN if text.strip().lower().startswith("yes") else SAFE_TARGET
