"""Memory-safe chunked token-level distillation losses for 48GB single-GPU training (乙).

Implements unified V2 objective strictly on assistant response tokens (`response_mask == 1`):
    L = (1 - lambda) * CE(y_anchor, p_s) + lambda * T^2 * D(p_t^T || p_s^T)

Key fixes from 5-agent pre-GPU audit:
1. Slices BOTH teacher and student logits (or lm_head rows) to `active_vocab_size` (e.g. 151,665)
   to handle Qwen2.5-7B (`152,064`) vs Qwen2.5-1.5B (`151,936`) lm_head padding cleanly.
2. Uses exact log-space JSD (`logaddexp(log_p_t, log_p_s) - log(2)`) with zero clamp discontinuities.
3. Provides `hidden_chunked_distillation_backward_torch`: projects hidden states through `lm_head`
   one chunk at a time AND runs `.backward()` per chunk. One 64-token FP32 buffer
   costs about 37 MiB for Qwen. Several coexist during JSD and its backward pass.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

LossType = Literal["sft", "forward_kl", "reverse_kl", "jsd"]


def _validate_loss(
    student: Any,
    teacher: Any | None,
    target_ids: Any,
    response_mask: Any,
    *,
    s_vocab: int,
    t_vocab: int | None,
    active_vocab_size: int | None,
    excluded_pad_id: int | None,
    loss_type: LossType,
    temperature: float,
    kl_weight_lambda: float,
    chunk_size: int,
) -> int:
    if loss_type not in ("sft", "forward_kl", "reverse_kl", "jsd"):
        raise ValueError(f"Unsupported loss_type: {loss_type}")
    if not math.isfinite(temperature) or temperature <= 0 or chunk_size <= 0:
        raise ValueError("temperature and chunk_size must be positive and finite")
    if not 0 <= kl_weight_lambda <= 1:
        raise ValueError("kl_weight_lambda must be in [0, 1]")
    if student.ndim != 3 or student.shape[:2] != target_ids.shape or response_mask.shape != target_ids.shape:
        raise ValueError("Student, targets and response mask must share [batch, sequence] axes")
    if loss_type != "sft" and kl_weight_lambda > 0:
        if teacher is None or t_vocab is None:
            raise ValueError("Distillation requires teacher logits or hidden states and lm_head")
        if teacher.ndim != 3 or student.shape[:2] != teacher.shape[:2]:
            raise ValueError("Teacher and student batch/sequence shape mismatch")
        if active_vocab_size is None and t_vocab != s_vocab:
            raise ValueError(f"Vocab mismatch: student={s_vocab}, teacher={t_vocab}. Pass active_vocab_size.")
    else:
        t_vocab = s_vocab
    active = s_vocab if active_vocab_size is None else active_vocab_size
    if not 0 < active <= min(s_vocab, t_vocab):
        raise ValueError(f"Invalid active_vocab_size={active} for vocab sizes ({s_vocab}, {t_vocab})")
    if excluded_pad_id is not None and (active < 2 or not 0 <= excluded_pad_id < active):
        raise ValueError("Invalid excluded_pad_id")
    return active


def _validate_targets(y: Any, active: int, excluded_pad_id: int | None) -> None:
    invalid = (y < 0) | (y >= active)
    if excluded_pad_id is not None:
        invalid |= y == excluded_pad_id
    if invalid.any():
        raise ValueError("Supervised targets contain a dedicated pad or an ID outside the active vocabulary")


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    max_val = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_val
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum_exp


def chunked_distillation_loss_numpy(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray | None,
    target_ids: np.ndarray,
    response_mask: np.ndarray,
    *,
    loss_type: LossType = "forward_kl",
    temperature: float = 1.0,
    kl_weight_lambda: float = 1.0,
    chunk_size: int = 64,
    active_vocab_size: int | None = None,
    excluded_pad_id: int | None = None,
) -> tuple[float, np.ndarray, int]:
    """Compute masked chunked distillation loss and exact dL/d(student_logits) in NumPy."""
    s_vocab = student_logits.shape[-1]
    v_eff = _validate_loss(
        student_logits, teacher_logits, target_ids, response_mask, s_vocab=s_vocab,
        t_vocab=teacher_logits.shape[-1] if teacher_logits is not None else None,
        active_vocab_size=active_vocab_size, excluded_pad_id=excluded_pad_id, loss_type=loss_type,
        temperature=temperature, kl_weight_lambda=kl_weight_lambda, chunk_size=chunk_size,
    )
    if not np.issubdtype(target_ids.dtype, np.integer):
        raise ValueError("Target IDs must be integers")

    flat_mask = response_mask.reshape(-1) > 0
    active_indices = np.flatnonzero(flat_mask)
    n_active = int(active_indices.size)
    grad_flat = np.zeros((student_logits.shape[0] * student_logits.shape[1], s_vocab), dtype=np.float64)
    if n_active == 0:
        return 0.0, grad_flat.reshape(student_logits.shape), 0

    columns = np.arange(v_eff)
    if excluded_pad_id is not None:
        columns = np.delete(columns, excluded_pad_id)
    s_flat = student_logits.reshape(-1, s_vocab)
    t_flat = teacher_logits.reshape(-1, teacher_logits.shape[-1]) if teacher_logits is not None else None
    y_flat = target_ids.reshape(-1)
    _validate_targets(y_flat[active_indices], v_eff, excluded_pad_id)

    ce_weight = 1.0 if loss_type == "sft" else (1.0 - kl_weight_lambda)
    kl_weight = 0.0 if loss_type == "sft" else kl_weight_lambda

    total_loss = 0.0
    log2 = math.log(2.0)

    for start in range(0, n_active, chunk_size):
        idx = active_indices[start : start + chunk_size]
        index = np.ix_(idx, columns)
        s_chunk = s_flat[index].astype(np.float64)
        y_chunk = y_flat[idx]
        if excluded_pad_id is not None:
            y_chunk = y_chunk - (y_chunk > excluded_pad_id)

        chunk_loss = np.zeros(idx.size, dtype=np.float64)
        chunk_grad = np.zeros_like(s_chunk, dtype=np.float64)

        if ce_weight > 0.0:
            log_p_s1 = _log_softmax_np(s_chunk)
            p_s1 = np.exp(log_p_s1)
            row_idx = np.arange(idx.size)
            ce_tok = -log_p_s1[row_idx, y_chunk]
            chunk_loss += ce_weight * ce_tok

            grad_ce = p_s1.copy()
            grad_ce[row_idx, y_chunk] -= 1.0
            chunk_grad += ce_weight * grad_ce

        if kl_weight > 0.0:
            assert t_flat is not None
            t_chunk = t_flat[index].astype(np.float64)
            log_p_s = _log_softmax_np(s_chunk / temperature)
            log_p_t = _log_softmax_np(t_chunk / temperature)
            p_s = np.exp(log_p_s)
            p_t = np.exp(log_p_t)
            scale = kl_weight * (temperature ** 2)

            if loss_type == "forward_kl":
                div = np.sum(p_t * (log_p_t - log_p_s), axis=-1)
                grad_div_z = (p_s - p_t) / temperature
            elif loss_type == "reverse_kl":
                log_ratio = log_p_s - log_p_t
                div = np.sum(p_s * log_ratio, axis=-1)
                grad_div_z = p_s * (log_ratio - div[:, None]) / temperature
            elif loss_type == "jsd":
                # Exact log-space mixture: log(0.5 * (p_t + p_s)) without clamp discontinuities
                log_m = np.logaddexp(log_p_t, log_p_s) - log2
                kl_tm = np.sum(p_t * (log_p_t - log_m), axis=-1)
                kl_sm = np.sum(p_s * (log_p_s - log_m), axis=-1)
                div = 0.5 * (kl_tm + kl_sm)
                grad_div_z = 0.5 * p_s * ((log_p_s - log_m) - kl_sm[:, None]) / temperature
            else:
                raise ValueError(f"Unsupported loss_type: {loss_type}")

            chunk_loss += scale * div
            chunk_grad += scale * grad_div_z

        total_loss += float(np.sum(chunk_loss))
        grad_flat[index] = chunk_grad / n_active

    return total_loss / n_active, grad_flat.reshape(student_logits.shape), n_active


def _torch_chunk_token_loss(
    s_chunk: Any,
    t_chunk: Any | None,
    y_chunk: Any,
    *,
    loss_type: LossType,
    temperature: float,
    kl_weight_lambda: float,
    excluded_pad_id: int | None = None,
) -> Any:
    """Compute per-token fp32 loss on a single active chunk [C, V_eff]."""
    import torch
    import torch.nn.functional as F

    # Remove a dedicated pad from both distributions; using -inf would make
    # KL(log_target=True) compute 0 * (-inf - -inf). Never remove shared EOS.
    if excluded_pad_id is not None:
        pad = excluded_pad_id
        s_chunk = torch.cat((s_chunk[:, :pad], s_chunk[:, pad + 1:]), dim=1)
        if t_chunk is not None:
            t_chunk = torch.cat((t_chunk[:, :pad], t_chunk[:, pad + 1:]), dim=1)
        y_chunk = y_chunk - (y_chunk > pad).long()

    ce_weight = 1.0 if loss_type == "sft" else (1.0 - kl_weight_lambda)
    kl_weight = 0.0 if loss_type == "sft" else kl_weight_lambda

    chunk_loss = s_chunk.new_zeros((s_chunk.size(0),), dtype=torch.float32)

    if ce_weight > 0.0:
        ce_tok = F.cross_entropy(s_chunk, y_chunk, reduction="none")
        chunk_loss = chunk_loss + ce_weight * ce_tok

    if kl_weight > 0.0:
        assert t_chunk is not None
        log_p_s = F.log_softmax(s_chunk / temperature, dim=-1)
        log_p_t = F.log_softmax(t_chunk / temperature, dim=-1)
        scale = kl_weight * (temperature ** 2)

        if loss_type == "forward_kl":
            div = F.kl_div(log_p_s, log_p_t, log_target=True, reduction="none").sum(dim=-1)
        elif loss_type == "reverse_kl":
            div = F.kl_div(log_p_t, log_p_s, log_target=True, reduction="none").sum(dim=-1)
        elif loss_type == "jsd":
            log_m = torch.logaddexp(log_p_t, log_p_s) - math.log(2.0)
            kl_tm = F.kl_div(log_m, log_p_t, log_target=True, reduction="none").sum(dim=-1)
            kl_sm = F.kl_div(log_m, log_p_s, log_target=True, reduction="none").sum(dim=-1)
            div = 0.5 * (kl_tm + kl_sm)
        else:
            raise ValueError(f"Unsupported loss_type: {loss_type}")

        chunk_loss = chunk_loss + scale * div

    return chunk_loss


def chunked_distillation_loss_torch(
    student_logits: Any,
    teacher_logits: Any,
    target_ids: Any,
    response_mask: Any,
    *,
    loss_type: LossType = "forward_kl",
    temperature: float = 1.0,
    kl_weight_lambda: float = 1.0,
    chunk_size: int = 64,
    active_vocab_size: int | None = None,
    excluded_pad_id: int | None = None,
) -> tuple[Any, int]:
    """Reference for precomputed logits. Checkpoint token losses to release FP32 intermediates.

    Inputs and their gradients are still full size. Use the hidden-state path for training.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    v_eff = _validate_loss(
        student_logits, teacher_logits, target_ids, response_mask, s_vocab=student_logits.size(-1),
        t_vocab=teacher_logits.size(-1) if teacher_logits is not None else None,
        active_vocab_size=active_vocab_size, excluded_pad_id=excluded_pad_id, loss_type=loss_type,
        temperature=temperature, kl_weight_lambda=kl_weight_lambda, chunk_size=chunk_size,
    )
    if target_ids.dtype != torch.long:
        raise ValueError("Target IDs must be torch.long")

    flat_mask = response_mask.reshape(-1) > 0
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return student_logits[..., :0].sum(), 0

    s_flat = student_logits[..., :v_eff].reshape(-1, v_eff)
    t_flat = None
    if loss_type != "sft" and kl_weight_lambda > 0:
        t_flat = teacher_logits.detach()[..., :v_eff].reshape(-1, v_eff)
    y_flat = target_ids.reshape(-1)
    _validate_targets(y_flat.index_select(0, active_idx), v_eff, excluded_pad_id)

    def chunk_sum(idx: Any) -> Any:
        return _torch_chunk_token_loss(
            s_flat.index_select(0, idx).float(),
            t_flat.index_select(0, idx).float() if t_flat is not None else None,
            y_flat.index_select(0, idx),
            loss_type=loss_type,
            temperature=temperature,
            kl_weight_lambda=kl_weight_lambda,
            excluded_pad_id=excluded_pad_id,
        ).sum()

    total_loss = student_logits.new_zeros((), dtype=torch.float32)
    for idx in active_idx.split(chunk_size):
        total_loss = total_loss + checkpoint(chunk_sum, idx, use_reentrant=False)

    return total_loss / n_active, n_active


def hidden_chunked_distillation_backward_torch(
    student_hidden: Any,
    student_lm_head: Any,
    teacher_hidden: Any | None,
    teacher_lm_head: Any | None,
    target_ids: Any,
    response_mask: Any,
    *,
    loss_type: LossType = "forward_kl",
    temperature: float = 1.0,
    kl_weight_lambda: float = 1.0,
    chunk_size: int = 64,
    active_vocab_size: int | None = None,
    excluded_pad_id: int | None = None,
) -> tuple[float, int]:
    """O(chunk_size * V) logit memory backward pass over last hidden states.

    Projects only `chunk_size` active response tokens through `lm_head` at a time, runs
    `chunk_loss.backward()` immediately to free fp32 logit/KL graphs, accumulates `dL/dh_s`,
    and performs a single backward call through the student transformer backbone.
    """
    import torch
    import torch.nn.functional as F

    v_eff = _validate_loss(
        student_hidden, teacher_hidden, target_ids, response_mask, s_vocab=student_lm_head.weight.size(0),
        t_vocab=teacher_lm_head.weight.size(0) if teacher_lm_head is not None else None,
        active_vocab_size=active_vocab_size, excluded_pad_id=excluded_pad_id, loss_type=loss_type,
        temperature=temperature, kl_weight_lambda=kl_weight_lambda, chunk_size=chunk_size,
    )
    if target_ids.dtype != torch.long:
        raise ValueError("Target IDs must be torch.long")

    flat_mask = response_mask.reshape(-1) > 0
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return 0.0, 0

    s_h_flat = student_hidden.reshape(-1, student_hidden.size(-1))
    s_h_act = s_h_flat.index_select(0, active_idx)
    y_act = target_ids.reshape(-1).index_select(0, active_idx)
    _validate_targets(y_act, v_eff, excluded_pad_id)

    s_weight = student_lm_head.weight
    s_bias = getattr(student_lm_head, "bias", None)
    s_w_slice = s_weight[:v_eff]
    s_b_slice = s_bias[:v_eff] if s_bias is not None else None

    use_teacher = loss_type != "sft" and kl_weight_lambda > 0.0
    t_h_act = None
    t_w_slice = None
    t_b_slice = None
    if use_teacher:
        t_h_act = teacher_hidden.detach().reshape(-1, teacher_hidden.size(-1)).index_select(0, active_idx)
        t_weight = teacher_lm_head.weight
        t_bias = getattr(teacher_lm_head, "bias", None)
        t_w_slice = t_weight[:v_eff].detach()
        t_b_slice = t_bias[:v_eff].detach() if t_bias is not None else None

    h_grad_accum = torch.zeros_like(s_h_act)
    total_loss_val = student_hidden.new_zeros((), dtype=torch.float32)

    for start in range(0, n_active, chunk_size):
        end = min(start + chunk_size, n_active)
        h_s_leaf = s_h_act[start:end].detach().requires_grad_(True)
        y_chunk = y_act[start:end]

        s_logits_chunk = F.linear(h_s_leaf, s_w_slice, s_b_slice).float()
        if use_teacher:
            assert t_h_act is not None and t_w_slice is not None
            with torch.no_grad():
                t_logits_chunk = F.linear(t_h_act[start:end], t_w_slice, t_b_slice).float()
        else:
            t_logits_chunk = None

        chunk_loss = _torch_chunk_token_loss(
            s_logits_chunk,
            t_logits_chunk,
            y_chunk,
            loss_type=loss_type,
            temperature=temperature,
            kl_weight_lambda=kl_weight_lambda,
            excluded_pad_id=excluded_pad_id,
        )
        scaled_loss = chunk_loss.sum() / float(n_active)
        scaled_loss.backward()

        total_loss_val += scaled_loss.detach()
        assert h_s_leaf.grad is not None
        h_grad_accum[start:end] = h_s_leaf.grad
        del s_logits_chunk, t_logits_chunk, chunk_loss, scaled_loss, h_s_leaf

    # Single backbone backward pass using exact accumulated hidden-state gradients
    s_h_act.backward(h_grad_accum)
    return float(total_loss_val.item()), n_active
