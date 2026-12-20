"""Chunked token-level distillation losses for 48GB single-GPU safety (Primary Owner: 乙).

Implements unified V2 objective strictly on assistant response tokens (`response_mask == 1`):
    L = (1 - lambda) * CE(y_anchor, p_s) + lambda * T^2 * D(p_t^T || p_s^T)

Supported divergence types:
- `sft`        : pure cross-entropy on target token IDs (ignores kl_weight_lambda)
- `forward_kl` : KL(p_t^T || p_s^T)
- `reverse_kl` : KL(p_s^T || p_t^T)
- `jsd`        : 0.5 * KL(p_t^T || m) + 0.5 * KL(p_s^T || m), m = 0.5 * (p_t^T + p_s^T)

Includes:
1. Exact NumPy implementation (+ analytical student-logit gradients) for local CPU testing & CI.
2. PyTorch chunked implementation (lazy-imported) for real 48GB L40S GPU training.
"""

from __future__ import annotations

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
) -> tuple[float, np.ndarray, int]:
    """Compute masked chunked distillation loss and exact dL/d(student_logits) in NumPy.

    Args:
        student_logits: Shape [B, L, V].
        teacher_logits: Shape [B, L, V].
        target_ids: Integer token IDs of shape [B, L].
        response_mask: Binary mask of shape [B, L] (1 on supervised assistant tokens, 0 elsewhere).
        loss_type: One of 'sft', 'forward_kl', 'reverse_kl', 'jsd'.
        temperature: Softmax temperature T > 0.
        kl_weight_lambda: Interpolation weight in [0, 1].
        chunk_size: Number of active response tokens processed per chunk.

    Returns:
        (scalar_loss, grad_student_logits [B, L, V], active_supervised_tokens)
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"Logit shape mismatch: {student_logits.shape} vs {teacher_logits.shape}")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if not (0.0 <= kl_weight_lambda <= 1.0):
        raise ValueError("kl_weight_lambda must be in [0, 1]")

    flat_mask = response_mask.reshape(-1) > 0
    active_indices = np.flatnonzero(flat_mask)
    n_active = int(active_indices.size)
    grad_flat = np.zeros((student_logits.shape[0] * student_logits.shape[1], student_logits.shape[2]), dtype=np.float64)
    if n_active == 0:
        return 0.0, grad_flat.reshape(student_logits.shape), 0

    s_flat = student_logits.reshape(-1, student_logits.shape[2]).astype(np.float64)
    t_flat = teacher_logits.reshape(-1, teacher_logits.shape[2]).astype(np.float64)
    y_flat = target_ids.reshape(-1)

    ce_weight = 1.0 if loss_type == "sft" else (1.0 - kl_weight_lambda)
    kl_weight = 0.0 if loss_type == "sft" else kl_weight_lambda

    total_loss = 0.0
    eps = 1e-12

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
                # d(sum p_s (log p_s - log p_t)) / d(z_s) = p_s * ((log p_s - log p_t) - div) / T
                grad_div_z = p_s * (log_ratio - div[:, None]) / temperature
            elif loss_type == "jsd":
                m = 0.5 * (p_t + p_s)
                log_m = np.log(np.clip(m, eps, None))
                kl_tm = np.sum(p_t * (log_p_t - log_m), axis=-1)
                kl_sm = np.sum(p_s * (log_p_s - log_m), axis=-1)
                div = 0.5 * (kl_tm + kl_sm)
                # d(JSD)/d(log_p_s) -> exact softmax Jacobian: 0.5 * p_s * ((log p_s - log m) - kl_sm) / T
                grad_div_z = 0.5 * p_s * ((log_p_s - log_m) - kl_sm[:, None]) / temperature
            else:
                raise ValueError(f"Unsupported loss_type: {loss_type}")

            chunk_loss += scale * div
            chunk_grad += scale * grad_div_z

        total_loss += float(np.sum(chunk_loss))
        grad_flat[idx] = chunk_grad / n_active

    return total_loss / n_active, grad_flat.reshape(student_logits.shape), n_active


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
) -> tuple[Any, int]:
    """Memory-efficient PyTorch chunked distillation loss for single 48GB GPU training."""
    import torch
    import torch.nn.functional as F

    flat_mask = response_mask.reshape(-1) > 0
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return student_logits.sum() * 0.0, 0

    vocab_size = student_logits.size(-1)
    s_flat = student_logits.reshape(-1, vocab_size)
    t_flat = teacher_logits.reshape(-1, vocab_size)
    y_flat = target_ids.reshape(-1)

    ce_weight = 1.0 if loss_type == "sft" else (1.0 - kl_weight_lambda)
    kl_weight = 0.0 if loss_type == "sft" else kl_weight_lambda

    total_loss = student_logits.new_zeros((), dtype=torch.float32)

    for start in range(0, n_active, max(1, chunk_size)):
        idx = active_idx[start : start + max(1, chunk_size)]
        s_chunk = s_flat.index_select(0, idx).float()
        t_chunk = t_flat.index_select(0, idx).detach().float()
        y_chunk = y_flat.index_select(0, idx)

        chunk_loss = s_chunk.new_zeros((idx.numel(),), dtype=torch.float32)

        if ce_weight > 0.0:
            ce_tok = F.cross_entropy(s_chunk, y_chunk, reduction="none")
            chunk_loss = chunk_loss + ce_weight * ce_tok

        if kl_weight > 0.0:
            log_p_s = F.log_softmax(s_chunk / temperature, dim=-1)
            log_p_t = F.log_softmax(t_chunk / temperature, dim=-1)
            p_s = log_p_s.exp()
            p_t = log_p_t.exp()
            scale = kl_weight * (temperature ** 2)

            if loss_type == "forward_kl":
                div = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
            elif loss_type == "reverse_kl":
                div = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
            elif loss_type == "jsd":
                m = 0.5 * (p_t + p_s)
                log_m = m.clamp_min(1e-12).log()
                div = 0.5 * ((p_t * (log_p_t - log_m)).sum(dim=-1) + (p_s * (log_p_s - log_m)).sum(dim=-1))
            else:
                raise ValueError(f"Unsupported loss_type: {loss_type}")

            chunk_loss = chunk_loss + scale * div

        total_loss = total_loss + chunk_loss.sum()

    return total_loss / n_active, n_active
