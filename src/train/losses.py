"""Memory-safe chunked token-level distillation losses for 48GB single-GPU training (乙).

Implements unified V2 objective strictly on assistant response tokens (`response_mask == 1`):
    L = (1 - lambda) * CE(y_anchor, p_s) + lambda * T^2 * D(p_t^T || p_s^T)

Key fixes from 5-agent pre-GPU audit:
1. Slices BOTH teacher and student logits (or lm_head rows) to `active_vocab_size` (e.g. 151,665)
   to handle Qwen2.5-7B (`152,064`) vs Qwen2.5-1.5B (`151,936`) lm_head padding cleanly.
2. Uses exact log-space JSD (`logaddexp(log_p_t, log_p_s) - log(2)`) with zero clamp discontinuities.
3. Provides `hidden_chunked_distillation_backward_torch`: projects hidden states through `lm_head`
   one chunk at a time AND runs `.backward()` per chunk, keeping peak logit/KL VRAM < 0.4 GB
   even for `jsd` on long sequences (instead of holding all chunks in one giant autograd graph!).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

LossType = Literal["sft", "forward_kl", "reverse_kl", "jsd"]


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    max_val = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_val
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum_exp


def chunked_distillation_loss_numpy(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    target_ids: np.ndarray,
    response_mask: np.ndarray,
    *,
    loss_type: LossType = "forward_kl",
    temperature: float = 1.0,
    kl_weight_lambda: float = 1.0,
    chunk_size: int = 64,
    active_vocab_size: int | None = None,
) -> tuple[float, np.ndarray, int]:
    """Compute masked chunked distillation loss and exact dL/d(student_logits) in NumPy."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if not (0.0 <= kl_weight_lambda <= 1.0):
        raise ValueError("kl_weight_lambda must be in [0, 1]")

    s_vocab = student_logits.shape[-1]
    t_vocab = teacher_logits.shape[-1]
    if active_vocab_size is not None:
        if active_vocab_size > s_vocab or active_vocab_size > t_vocab:
            raise ValueError(f"active_vocab_size={active_vocab_size} exceeds logit dims ({s_vocab}, {t_vocab})")
        v_eff = active_vocab_size
    else:
        if s_vocab != t_vocab:
            raise ValueError(
                f"Logit vocab mismatch: student={s_vocab} vs teacher={t_vocab}. Pass active_vocab_size to slice."
            )
        v_eff = s_vocab

    if student_logits.shape[:2] != teacher_logits.shape[:2]:
        raise ValueError(f"Batch/seq shape mismatch: {student_logits.shape[:2]} vs {teacher_logits.shape[:2]}")

    flat_mask = response_mask.reshape(-1) > 0
    active_indices = np.flatnonzero(flat_mask)
    n_active = int(active_indices.size)
    grad_flat = np.zeros((student_logits.shape[0] * student_logits.shape[1], s_vocab), dtype=np.float64)
    if n_active == 0:
        return 0.0, grad_flat.reshape(student_logits.shape), 0

    s_flat = student_logits[..., :v_eff].reshape(-1, v_eff).astype(np.float64)
    t_flat = teacher_logits[..., :v_eff].reshape(-1, v_eff).astype(np.float64)
    y_flat = target_ids.reshape(-1)

    ce_weight = 1.0 if loss_type == "sft" else (1.0 - kl_weight_lambda)
    kl_weight = 0.0 if loss_type == "sft" else kl_weight_lambda

    total_loss = 0.0
    log2 = math.log(2.0)

    for start in range(0, n_active, max(1, chunk_size)):
        idx = active_indices[start : start + max(1, chunk_size)]
        s_chunk = s_flat[idx]
        t_chunk = t_flat[idx]
        y_chunk = y_flat[idx]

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
        grad_flat[idx, :v_eff] = chunk_grad / n_active

    return total_loss / n_active, grad_flat.reshape(student_logits.shape), n_active


def _torch_chunk_token_loss(
    s_chunk: Any,
    t_chunk: Any | None,
    y_chunk: Any,
    *,
    loss_type: LossType,
    temperature: float,
    kl_weight_lambda: float,
) -> Any:
    """Compute per-token fp32 loss on a single active chunk [C, V_eff]."""
    import torch
    import torch.nn.functional as F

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
) -> tuple[Any, int]:
    """Differentiable logit-level PyTorch distillation loss with strict vocab slicing & validation."""
    import torch

    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if not (0.0 <= kl_weight_lambda <= 1.0):
        raise ValueError("kl_weight_lambda must be in [0, 1]")

    s_vocab = student_logits.size(-1)
    t_vocab = teacher_logits.size(-1)
    if active_vocab_size is not None:
        if active_vocab_size > s_vocab or active_vocab_size > t_vocab:
            raise ValueError(f"active_vocab_size={active_vocab_size} exceeds logit dims ({s_vocab}, {t_vocab})")
        v_eff = active_vocab_size
    else:
        if s_vocab != t_vocab:
            raise ValueError(
                f"Logit vocab mismatch: student={s_vocab} vs teacher={t_vocab}. Pass active_vocab_size to slice."
            )
        v_eff = s_vocab

    if student_logits.shape[:2] != teacher_logits.shape[:2]:
        raise ValueError(f"Batch/seq shape mismatch: {student_logits.shape[:2]} vs {teacher_logits.shape[:2]}")

    flat_mask = response_mask.reshape(-1) > 0
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return student_logits.sum() * 0.0, 0

    s_flat = student_logits[..., :v_eff].reshape(-1, v_eff)
    t_flat = teacher_logits[..., :v_eff].reshape(-1, v_eff)
    y_flat = target_ids.reshape(-1)

    total_loss = student_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n_active, max(1, chunk_size)):
        idx = active_idx[start : start + max(1, chunk_size)]
        s_chunk = s_flat.index_select(0, idx).float()
        t_chunk = t_flat.index_select(0, idx).detach().float()
        y_chunk = y_flat.index_select(0, idx)
        chunk_loss = _torch_chunk_token_loss(
            s_chunk,
            t_chunk,
            y_chunk,
            loss_type=loss_type,
            temperature=temperature,
            kl_weight_lambda=kl_weight_lambda,
        )
        total_loss = total_loss + chunk_loss.sum()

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
) -> tuple[float, int]:
    """True O(chunk_size * V) VRAM backward pass over last hidden states (peak < 0.4 GB on 48GB GPU).

    Projects only `chunk_size` active response tokens through `lm_head` at a time, runs
    `chunk_loss.backward()` immediately to free fp32 logit/KL graphs, accumulates `dL/dh_s`,
    and performs a single backward call through the student transformer backbone.
    """
    import torch
    import torch.nn.functional as F

    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if not (0.0 <= kl_weight_lambda <= 1.0):
        raise ValueError("kl_weight_lambda must be in [0, 1]")

    flat_mask = response_mask.reshape(-1) > 0
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return 0.0, 0

    s_h_flat = student_hidden.reshape(-1, student_hidden.size(-1))
    s_h_act = s_h_flat.index_select(0, active_idx)
    y_act = target_ids.reshape(-1).index_select(0, active_idx)

    s_weight = student_lm_head.weight
    s_bias = getattr(student_lm_head, "bias", None)
    v_eff = active_vocab_size if active_vocab_size is not None else s_weight.size(0)
    s_w_slice = s_weight[:v_eff]
    s_b_slice = s_bias[:v_eff] if s_bias is not None else None

    use_teacher = loss_type != "sft" and kl_weight_lambda > 0.0
    t_h_act = None
    t_w_slice = None
    t_b_slice = None
    if use_teacher:
        if teacher_hidden is None or teacher_lm_head is None:
            raise ValueError(f"loss_type={loss_type!r} requires teacher_hidden and teacher_lm_head.")
        t_h_act = teacher_hidden.reshape(-1, teacher_hidden.size(-1)).index_select(0, active_idx).detach()
        t_weight = teacher_lm_head.weight
        t_bias = getattr(teacher_lm_head, "bias", None)
        if v_eff > t_weight.size(0) or v_eff > s_weight.size(0):
            raise ValueError(f"active_vocab_size={v_eff} exceeds lm_head sizes ({s_weight.size(0)}, {t_weight.size(0)})")
        t_w_slice = t_weight[:v_eff].detach()
        t_b_slice = t_bias[:v_eff].detach() if t_bias is not None else None

    h_grad_accum = torch.zeros_like(s_h_act)
    total_loss_val = 0.0

    for start in range(0, n_active, max(1, chunk_size)):
        end = min(start + max(1, chunk_size), n_active)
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
        )
        scaled_loss = chunk_loss.sum() / float(n_active)
        scaled_loss.backward()

        total_loss_val += float(scaled_loss.detach().item())
        assert h_s_leaf.grad is not None
        h_grad_accum[start:end] = h_s_leaf.grad
        del s_logits_chunk, t_logits_chunk, chunk_loss, scaled_loss, h_s_leaf

    # Single backbone backward pass using exact accumulated hidden-state gradients
    s_h_act.backward(h_grad_accum)
    return total_loss_val, n_active
