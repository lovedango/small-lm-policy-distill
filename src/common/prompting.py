"""Unified chat-prompt formatting, prefix_mode handling, and dual-EOS hygiene.

Shared across generate_trajectories.py, run_distill.py, smoke_distill.py, run_rlvr.py, and run_eval.py
so Stage-1, Stage-2, and Pilot evaluation ALWAYS follow identical prompt and EOS boundaries.
"""

from __future__ import annotations

from typing import Any, Literal

PrefixMode = Literal["assistant_prefill", "user_draft"]


def format_chat_prompt(
    tokenizer: Any,
    *,
    system_prompt: str,
    question: str,
    prefix_text: str | None = "",
    prefix_mode: PrefixMode = "assistant_prefill",
) -> str:
    """Format a chat prompt cleanly supporting both `assistant_prefill` and `user_draft`."""
    if prefix_mode not in ("assistant_prefill", "user_draft"):
        raise ValueError(f"Unknown prefix_mode: {prefix_mode}")
    clean_prefix = (prefix_text or "").strip()

    if clean_prefix and prefix_mode == "user_draft":
        user_content = (
            f"{question}\n\n"
            f"An earlier draft attempted the first step:\n{clean_prefix}\n\n"
            "Verify this draft step carefully. If it contains an error, correct it explicitly "
            "using \"Correction: <correct intermediate value>\" and continue to the final answer."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    base = str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    if clean_prefix:
        # Ensure clean separation after assistant prefill step
        return f"{base}{clean_prefix}\n"
    return base


def extract_eos_token_ids(tokenizer: Any, model: Any | None = None) -> set[int]:
    """Collect all valid EOS token IDs (handles Qwen2.5 dual EOS `[151645, 151643]`)."""
    eos_ids: set[int] = set()
    for obj in (getattr(model, "generation_config", None), getattr(model, "config", None), tokenizer):
        if obj is None:
            continue
        raw = getattr(obj, "eos_token_id", None)
        if isinstance(raw, int):
            eos_ids.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, int):
                    eos_ids.add(item)
    return eos_ids


def trim_generated_ids(
    resp_ids: list[int],
    *,
    eos_ids: set[int],
    pad_token_id: int | None,
    max_new_tokens: int,
) -> tuple[list[int], bool]:
    """Trim generated response IDs right AFTER the first EOS token and determine truncation accurately.

    Unlike naive `ids[ids != pad_token_id]`, this preserves a terminating EOS token even when
    `pad_token_id` shares an ID with one of the model's EOS tokens.
    """
    trimmed: list[int] = []
    hit_eos = False
    for tok_id in resp_ids:
        if tok_id in eos_ids:
            trimmed.append(tok_id)
            hit_eos = True
            break
        if pad_token_id is not None and tok_id == pad_token_id:
            break
        trimmed.append(tok_id)

    is_truncated = (not hit_eos) and (len(trimmed) >= max_new_tokens)
    return trimmed, is_truncated
