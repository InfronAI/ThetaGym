"""Permutation-invariant weight and optimizer-moment telemetry across four architectures."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import Tensor, nn

from ..spec import require
from ..live import probe as canonical_probe


def final_feature_prefix(arch: str) -> str:
    return "0." + {"mlp": "head.0", "cnn": "fc.4", "pool": "fc.4"}.get(arch, "out")


def extract_moments(
    net: nn.Module, opt_state: dict[str, Any]
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    state_map: dict[int, dict[str, Any]] = opt_state.get("state", {})
    m1: dict[str, Tensor] = {}
    m2: dict[str, Tensor] = {}
    for idx, (name, param) in enumerate(net.named_parameters()):
        slot = state_map.get(idx)
        if slot is not None and "exp_avg" in slot and "exp_avg_sq" in slot:
            m1[name] = slot["exp_avg"].detach().cpu().float().clone()
            m2[name] = slot["exp_avg_sq"].detach().cpu().float().clone()
        else:
            zeros = torch.zeros_like(param, device="cpu", dtype=torch.float32)
            m1[name] = zeros
            m2[name] = zeros.clone()
    return m1, m2


def permute_channel_axis(tensors: dict[str, Tensor], arch: str, order: Tensor) -> dict[str, Tensor]:
    out = dict(tensors)
    prefix = final_feature_prefix(arch)
    w_key, b_key = prefix + ".weight", prefix + ".bias"
    w = out[w_key]
    if w.ndim == 2:
        out[w_key] = w[order].contiguous()
    elif w.ndim == 4:
        out[w_key] = w[order].contiguous()
    else:
        raise ValueError(f"Unsupported feature weight rank {w.ndim}")
    out[b_key] = out[b_key][order].contiguous()
    out["1.weight"] = out["1.weight"][:, order].contiguous()
    return out


def canonical_order(
    state: dict[str, Tensor], arch: str, anchor: np.ndarray | None = None
) -> tuple[Tensor, np.ndarray]:
    prefix = final_feature_prefix(arch)
    incoming = np.column_stack(
        (
            state[prefix + ".weight"].detach().cpu().numpy().reshape(32, -1),
            state[prefix + ".bias"].detach().cpu().numpy().reshape(32),
        )
    ).astype(np.float64)
    outgoing = state["1.weight"].detach().cpu().numpy().T.astype(np.float64)
    sig = np.column_stack(
        [
            arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-15)
            for arr in (incoming, outgoing)
        ]
    )
    raw = np.column_stack((incoming, outgoing))
    order = np.lexsort(raw.T[::-1])
    if anchor is not None:
        _, assignment = linear_sum_assignment(cdist(anchor, sig[order], "sqeuclidean"))
        order = order[assignment]
    return torch.as_tensor(order.astype(np.int64)), sig[order]


def shuffled_snapshot(
    state: dict[str, Tensor],
    m1: dict[str, Tensor],
    m2: dict[str, Tensor],
    arch: str,
    seed: int,
    stage: int,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(9_500_000 + seed * 37 + stage)
    perm = torch.randperm(32, generator=gen)
    return (
        permute_channel_axis(state, arch, perm),
        permute_channel_axis(m1, arch, perm),
        permute_channel_axis(m2, arch, perm),
    )


def _flat_parts(tensors: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    body = torch.cat(
        [
            v.detach().cpu().double().flatten()
            for k, v in sorted(tensors.items())
            if k.startswith("0.")
        ]
    )
    head = torch.cat(
        [
            v.detach().cpu().double().flatten()
            for k, v in sorted(tensors.items())
            if k.startswith("1.")
        ]
    )
    return body, head


def _all_flat(tensors: dict[str, Tensor]) -> Tensor:
    return torch.cat([v.detach().cpu().double().flatten() for _, v in sorted(tensors.items())])


def _sorted_norm(vec: Tensor) -> float:
    sq = (vec * vec).sort().values.sum().item()
    return math.sqrt(max(0.0, sq))


def _sorted_cos(a: Tensor, b: Tensor) -> float:
    na = _sorted_norm(a)
    nb = _sorted_norm(b)
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    dot = (a * b).sort().values.sum().item()
    return float(max(-1.0, min(1.0, dot / (na * nb))))


def compute_paid_telemetry(
    arch: str,
    anchor: np.ndarray,
    pre_state: dict[str, Tensor],
    post_state: dict[str, Tensor],
    pre_m1: dict[str, Tensor],
    post_m1: dict[str, Tensor],
    pre_m2: dict[str, Tensor],
    post_m2: dict[str, Tensor],
    lr: float,
) -> list[float]:
    pre_ord, _ = canonical_order(pre_state, arch, anchor)
    post_ord, _ = canonical_order(post_state, arch, anchor)

    w_pre = permute_channel_axis(pre_state, arch, pre_ord)
    w_post = permute_channel_axis(post_state, arch, post_ord)
    m1_pre = permute_channel_axis(pre_m1, arch, pre_ord)
    m1_post = permute_channel_axis(post_m1, arch, post_ord)
    m2_pre = permute_channel_axis(pre_m2, arch, pre_ord)
    m2_post = permute_channel_axis(post_m2, arch, post_ord)

    b_pre, h_pre = _flat_parts(w_pre)
    b_post, h_post = _flat_parts(w_post)
    weight_metrics = [
        round(_sorted_cos(b_pre, b_post), 6),
        round(_sorted_cos(h_pre, h_post), 6),
        round(_sorted_norm(b_post - b_pre) / max(1e-12, _sorted_norm(b_pre)), 6),
        round(_sorted_norm(h_post - h_pre) / max(1e-12, _sorted_norm(h_pre)), 6),
    ]

    fm1_pre, fm1_post = _all_flat(m1_pre), _all_flat(m1_post)
    fm2_pre, fm2_post = _all_flat(m2_pre), _all_flat(m2_post)
    n1_pre = _sorted_norm(fm1_pre)
    n1_post = _sorted_norm(fm1_post)
    n2_pre = _sorted_norm(fm2_pre)
    n2_post = _sorted_norm(fm2_post)

    m_cos = _sorted_cos(fm1_pre, fm1_post) if (n1_pre > 1e-15 and n1_post > 1e-15) else 1.0
    m_ratio = math.log1p(n1_post / max(n1_pre, 1e-9)) if n1_post > 1e-15 else 0.0
    v_drop = math.log1p(n2_pre / max(n2_post, 1e-15)) if n2_pre > 1e-15 else 0.0
    eff_step = lr * fm1_post.abs() / (fm2_post.clamp_min(0.0).sqrt() + 1e-8)
    pressure = math.log1p(_sorted_norm(eff_step) / math.sqrt(max(1, eff_step.numel())))

    moment_metrics = [
        round(m_cos, 6),
        round(min(m_ratio, 24.0), 6),
        round(min(v_drop, 24.0), 6),
        round(min(pressure, 24.0), 6),
    ]
    return weight_metrics + moment_metrics


def verified_paid_telemetry(
    net: nn.Module,
    train_data: tuple[Tensor, Tensor],
    arch: str,
    seed: int,
    stage: int,
    anchor: np.ndarray,
    pre_state: dict[str, Tensor],
    post_state: dict[str, Tensor],
    pre_opt: dict[str, Any],
    post_opt: dict[str, Any],
    lr: float,
    verify_permutation: bool = True,
) -> list[float]:
    pre_m1, pre_m2 = extract_moments(net, pre_opt)
    post_m1, post_m2 = extract_moments(net, post_opt)
    paid = compute_paid_telemetry(
        arch, anchor, pre_state, post_state, pre_m1, post_m1, pre_m2, post_m2, lr
    )
    if verify_permutation:
        shuf_w, shuf_m1, shuf_m2 = shuffled_snapshot(
            post_state, post_m1, post_m2, arch, seed, stage
        )
        try:
            p_native = canonical_probe(net, post_state, train_data)
            p_shuf = canonical_probe(net, shuf_w, train_data)
        finally:
            net.load_state_dict(post_state)
        require(p_native == p_shuf, "Probe changed under channel permutation")
        shuf_paid = compute_paid_telemetry(
            arch, anchor, pre_state, shuf_w, pre_m1, shuf_m1, pre_m2, shuf_m2, lr
        )
        require(paid == shuf_paid, "Paid weight/moment telemetry changed under channel permutation")
    return paid
