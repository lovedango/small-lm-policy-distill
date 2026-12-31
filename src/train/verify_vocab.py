"""Verify teacher/student tokenizer, model lm_head vocab size, and chat-template alignment (乙).

Explicitly handles the Qwen2.5-7B (`config.vocab_size=152064`) vs Qwen2.5-1.5B (`151936`)
padded lm_head dimension difference: both share identical active tokenizers (`151665` tokens),
so token-level KL MUST slice both models' logits to `shared_active_vocab_size`.

Usage:
    # Local CPU check:
    python -m src.train.verify_vocab --mock

    # Cloud GPU server check against real Qwen2.5 models:
    python -m src.train.verify_vocab --teacher Qwen/Qwen2.5-7B-Instruct \
        --student Qwen/Qwen2.5-1.5B-Instruct --out results/tables/vocab_audit_qwen25.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from src.common.prompting import extract_eos_token_ids
from src.common.revisions import REVISIONS


class TokenizerLike(Protocol):
    """Minimal tokenizer + config interface shared by HuggingFace wrappers and mock tokenizers."""

    vocab_size: int
    model_vocab_size: int
    eos_token_id: int | None
    bos_token_id: int | None
    pad_token_id: int | None

    def get_vocab(self) -> dict[str, int]: ...

    def encode_chat(self, system_prompt: str, user_text: str, assistant_prefix: str = "") -> list[int]: ...


@dataclass(frozen=True)
class VocabAuditReport:
    """Structured output of teacher-student tokenizer & lm_head compatibility check."""

    teacher_id: str
    student_id: str
    vocab_size_match: bool
    vocab_dict_exact_match: bool
    contiguous_ids: bool
    special_tokens_match: bool
    chat_boundary_match: bool
    teacher_vocab_size: int
    student_vocab_size: int
    teacher_model_vocab_size: int
    student_model_vocab_size: int
    shared_active_vocab_size: int
    lm_head_vocab_mismatch: bool
    requires_logit_slicing: bool
    mismatched_tokens_sample: list[str]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MockTokenizer:
    """Lightweight deterministic tokenizer for local CPU verification and unit tests."""

    def __init__(self, extra_token: str | None = None, model_vocab_size: int | None = None) -> None:
        base_tokens = [
            "<pad>", "<bos>", "<eos>", "<sys>", "<user>", "<assistant>",
            "Compute", "Step", "1:", "Correction:", "\\boxed{", "}", "+", "-", "*", "=",
        ] + [str(i) for i in range(100)]
        if extra_token:
            base_tokens.append(extra_token)
        self._vocab = {tok: idx for idx, tok in enumerate(base_tokens)}
        self.vocab_size = len(self._vocab)
        self.model_vocab_size = model_vocab_size if model_vocab_size is not None else len(self._vocab)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def __len__(self) -> int:
        return len(self._vocab)

    def encode_chat(self, system_prompt: str, user_text: str, assistant_prefix: str = "") -> list[int]:
        tokens = ["<bos>", "<sys>", *system_prompt.split()[:4], "<user>", *user_text.split(), "<assistant>"]
        if assistant_prefix:
            tokens.extend(assistant_prefix.split())
        return [self._vocab.get(tok, 0) for tok in tokens]


class HFTokenizerWrapper:
    """Adapter wrapping transformers.AutoTokenizer AND AutoConfig.vocab_size."""

    def __init__(self, model_id: str) -> None:
        try:
            from transformers import AutoConfig, AutoTokenizer
        except ImportError as err:
            raise RuntimeError("Real tokenizer verification requires `transformers` installed.") from err
        self._tok = AutoTokenizer.from_pretrained(model_id, revision=REVISIONS.get(model_id), trust_remote_code=False)
        cfg = AutoConfig.from_pretrained(model_id, revision=REVISIONS.get(model_id), trust_remote_code=False)
        self.vocab_size = int(self._tok.vocab_size)
        self.model_vocab_size = int(getattr(cfg, "vocab_size", len(self._tok)))
        self.eos_token_id = self._tok.eos_token_id
        self.bos_token_id = self._tok.bos_token_id
        self.pad_token_id = self._tok.pad_token_id

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok.get_vocab())

    def encode_chat(self, system_prompt: str, user_text: str, assistant_prefix: str = "") -> list[int]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        prompt_text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full_text = prompt_text + assistant_prefix
        return list(self._tok.encode(full_text, add_special_tokens=False))


def _contiguous(vocab: dict[str, int]) -> bool:
    return bool(vocab) and set(vocab.values()) == set(range(len(vocab)))


def configure_generation_vocab(model: Any, tokenizer: Any) -> int:
    """Verify actual input/output rows and restrict generation to decodable token IDs.

    A dedicated pad is never sampled. Qwen's second EOS also serves as pad, so
    the first such token is a valid response target and must remain available.
    """
    vocab = tokenizer.get_vocab()
    active = len(tokenizer)
    if len(vocab) != active or not _contiguous(vocab):
        raise ValueError("Tokenizer IDs must cover exactly [0, len(tokenizer))")
    head = model.get_output_embeddings().weight.size(0)
    embedding = model.get_input_embeddings().weight.size(0)
    if head != model.config.vocab_size or min(head, embedding) < active:
        raise ValueError(f"Incompatible vocab: active={active}, lm_head={head}, embeddings={embedding}, config={model.config.vocab_size}")
    eos_ids = extract_eos_token_ids(tokenizer, model)
    pad_id = tokenizer.pad_token_id
    if not eos_ids or any(i is None or not 0 <= i < active for i in [*eos_ids, pad_id]):
        raise ValueError("EOS and pad tokens must belong to the active vocabulary")
    suppressed = set(range(active, head))
    if pad_id not in eos_ids:
        suppressed.add(pad_id)
    model.generation_config.suppress_tokens = sorted(suppressed) or None
    model.generation_config.eos_token_id = sorted(eos_ids)
    return active


def audit_tokenizers(
    teacher: TokenizerLike,
    student: TokenizerLike,
    teacher_id: str,
    student_id: str,
) -> VocabAuditReport:
    """Compare tokenizer vocabularies, lm_head padded sizes, special tokens, and chat boundaries."""
    t_vocab = teacher.get_vocab()
    s_vocab = student.get_vocab()

    vocab_size_match = teacher.vocab_size == student.vocab_size and len(t_vocab) == len(s_vocab)
    mismatches: list[str] = []
    if t_vocab != s_vocab:
        all_keys = sorted(set(t_vocab.keys()) | set(s_vocab.keys()))
        for key in all_keys:
            if t_vocab.get(key) != s_vocab.get(key):
                mismatches.append(f"{key}: teacher={t_vocab.get(key)} vs student={s_vocab.get(key)}")
                if len(mismatches) >= 10:
                    break
    vocab_dict_exact_match = len(mismatches) == 0
    contiguous_ids = _contiguous(t_vocab) and _contiguous(s_vocab)

    special_tokens_match = (
        teacher.eos_token_id == student.eos_token_id
        and teacher.bos_token_id == student.bos_token_id
        and teacher.pad_token_id == student.pad_token_id
        and teacher.eos_token_id is not None
        and all(
            i is None or 0 <= i < len(t_vocab)
            for i in (teacher.eos_token_id, teacher.pad_token_id, teacher.bos_token_id)
        )
    )

    probes = [
        ("Solve step by step.", "Compute (12 + 8) * 3 - 5.", ""),
        ("Solve step by step.", "Compute (12 + 8) * 3 - 5.", "Step 1: 12 + 8 = 18."),
    ]
    chat_boundary_match = all(
        teacher.encode_chat(sys_p, usr, pref) == student.encode_chat(sys_p, usr, pref)
        for sys_p, usr, pref in probes
    )

    shared_active = min(len(t_vocab), len(s_vocab))
    t_mod_v = int(getattr(teacher, "model_vocab_size", len(t_vocab)))
    s_mod_v = int(getattr(student, "model_vocab_size", len(s_vocab)))
    lm_head_covers_active = (t_mod_v >= shared_active) and (s_mod_v >= shared_active)
    lm_head_mismatch = t_mod_v != s_mod_v
    requires_slicing = lm_head_mismatch or (t_mod_v > shared_active) or (s_mod_v > shared_active)

    passed = (
        vocab_size_match
        and vocab_dict_exact_match
        and contiguous_ids
        and special_tokens_match
        and chat_boundary_match
        and lm_head_covers_active
    )
    return VocabAuditReport(
        teacher_id=teacher_id,
        student_id=student_id,
        vocab_size_match=vocab_size_match,
        vocab_dict_exact_match=vocab_dict_exact_match,
        contiguous_ids=contiguous_ids,
        special_tokens_match=special_tokens_match,
        chat_boundary_match=chat_boundary_match,
        teacher_vocab_size=len(t_vocab),
        student_vocab_size=len(s_vocab),
        teacher_model_vocab_size=t_mod_v,
        student_model_vocab_size=s_mod_v,
        shared_active_vocab_size=shared_active,
        lm_head_vocab_mismatch=lm_head_mismatch,
        requires_logit_slicing=requires_slicing,
        mismatched_tokens_sample=mismatches,
        passed=passed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit teacher/student tokenizer, lm_head, and chat-template alignment.")
    parser.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--student", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--mock", action="store_true", help="Use lightweight mock tokenizers for local verification.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    if args.mock:
        # Simulate Qwen2.5 padded lm_head asymmetry (e.g., 128 vs 120) with identical active vocab (116)
        teacher_tok: TokenizerLike = MockTokenizer(model_vocab_size=128)
        student_tok: TokenizerLike = MockTokenizer(model_vocab_size=120)
        t_id, s_id = "mock-teacher-7b", "mock-student-1.5b"
    else:
        teacher_tok = HFTokenizerWrapper(args.teacher)
        student_tok = HFTokenizerWrapper(args.student)
        t_id, s_id = args.teacher, args.student

    report = audit_tokenizers(teacher_tok, student_tok, t_id, s_id)
    text = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
