#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PGR-Net (Upgraded Core Model -- Drop-in Replacement for model/pgr_net.py)
Repository: https://github.com/CNU-MedAI-Lab/PGR-Net

Architecture Highlights (~9.79M params at base_ch=32, pure FP32 numerically stable):
  1. Numerically Stable Windowed Multi-Scale RetNet (Pre-Norm + L2 Cosine QK + Bounded Sigmoid Gate
     + Shifted-Window multiplicative same-region mask, zero FP16/NaN blowup).
  2. Symmetric 5-Stage Residual + SE RetNet Backbone:
       ret_replace_at = ['enc3', 'enc4', 'bottleneck', 'dec4', 'dec3'] (shift=0/4 alternating)
       retention_at   = 'all' (parallel ROI + Global RetNet at e3, e4, bottleneck).
  3. Decoupled 3-Mode Dual-Fallback Routing (Empty-Slice vs Lesion-Present Global vs ROI Mode):
       - Gate 1 (SlicePresenceHead, Avg+Max+Std pooling, fused across e3/e4/bottleneck):
           Enforces anatomical monotonicity WT >= TC >= ET (p_tc <= p_wt, p_et <= p_tc).
           Routes empty slices via clean feature bypass + bounded per-class suppression (max 2.5),
           preventing empty slices from contaminating the positive-slice global branch.
       - Gate 2 (PerSampleROIScorer, instance-wise Avg+Max pooling):
           Calibrated ROI reliability conf = p_top * (0.5 + 0.5 * cert) in (0, 1) with tau_roi=0.68.
           Low-confidence lesion-present slices route to dedicated Full-Slice Global RetNet
           (trained with 20% stochastic positive-slice fallback dropout) with ZERO collapse.
  4. Confidence-Gated ROI-Only Skip Connections across ALL 4 Decoder Levels (e4, e3, e2, e1):
       - High-confidence ROI mode (a_skip -> 1):
           * e4 (20x20) & e3 (40x40) transmit ROI prior WinGS features (M_20, M_40).
           * High-res e2 (80x80) & e1 (160x160) transmit strictly ROI-only features via
             M_skip = M_box * (r_in + (1 - r_in) * Dilate(sigmoid(ds_wt))),
             blocking distant skull/vessel background noise while preserving tumor boundaries.
       - Low-confidence lesion-present fallback (a_skip -> 0):
           * ALL 4 skip connections revert to 100% full-slice features.
  5. High-Resolution Multi-Scale Boundary Refiner at dec1 (160x160) for small TC/ET boundaries.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from fvcore.nn import FlopCountAnalysis, parameter_count
except ImportError:
    FlopCountAnalysis = None
    parameter_count = None


# =============================================================================
# 1. ROI Prior, WinGS Spatial Guidance & Calibrated Per-Sample Fallback Helpers
# =============================================================================
def _resolve_roi_json_path(json_path: str) -> str:
    if os.path.exists(json_path):
        return json_path
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, os.path.basename(json_path)),
        os.path.join(here, "roi_candidates.json"),
        os.path.join(os.path.dirname(here), json_path),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"ROI prior JSON not found at '{json_path}'. Checked: {[json_path] + candidates}"
    )


class ROIPrior:
    def __init__(self, json_path: str = "model/roi_candidates.json", img_size: int = 160):
        resolved = _resolve_roi_json_path(json_path)
        with open(resolved, "r") as f:
            data = json.load(f)
        self.centers = [(item["center"][0] / img_size, item["center"][1] / img_size) for item in data]
        self.ratios = [item["size"] / img_size for item in data]

    def get(self) -> Tuple[List[Tuple[float, float]], List[float]]:
        return self.centers, self.ratios


def extract_roi_with_coord(x: torch.Tensor, cx: float, cy: float, r: float):
    B, C, H, W = x.shape
    cx_i = int(cx * W)
    cy_i = int(cy * H)
    size = int(r * H)
    half = max(size // 2, 1)
    x1 = max(cx_i - half, 0)
    x2 = min(cx_i + half, W)
    y1 = max(cy_i - half, 0)
    y2 = min(cy_i + half, H)
    if x2 <= x1:
        x2 = min(x1 + 1, W)
        x1 = max(x2 - 1, 0)
    if y2 <= y1:
        y2 = min(y1 + 1, H)
        y1 = max(y2 - 1, 0)
    return x[:, :, y1:y2, x1:x2], (x1, x2, y1, y2)


def precompute_wings_basis(
    centers: List[Tuple[float, float]],
    ratios: List[float],
    H: int,
    W: int,
    gaussian_sigma_ratio: float = 0.75,
    decay_sigma_ratio: float = 1.5,
) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    maps = []
    for (cx, cy), r in zip(centers, ratios):
        cx_i = cx * W
        cy_i = cy * H
        R = (r * H) / 2.0
        dist = torch.sqrt((xx - cx_i) ** 2 + (yy - cy_i) ** 2 + 1e-8)
        sigma_g = max(gaussian_sigma_ratio * (r * H), 1.0)
        gaussian = torch.exp(-(dist ** 2) / (2.0 * sigma_g ** 2))
        decay = torch.ones_like(dist)
        outside = dist > R
        sigma_d = max(decay_sigma_ratio * (r * H) / 2.0, 1.0)
        decay[outside] = torch.exp(-((dist[outside] - R) ** 2) / (2.0 * sigma_d ** 2))
        maps.append((gaussian * decay).unsqueeze(0))
    return torch.stack(maps, dim=0)  # [K, 1, H, W]


def precompute_roi_boxes_mask(
    centers: List[Tuple[float, float]],
    ratios: List[float],
    H: int = 160,
    W: int = 160,
) -> torch.Tensor:
    """Binary [K, H, W] ROI box masks for tight ROI-only skips and optional GT ROI supervision."""
    masks = torch.zeros((len(centers), H, W), dtype=torch.float32)
    for idx, ((cx, cy), r) in enumerate(zip(centers, ratios)):
        cx_i = int(cx * W)
        cy_i = int(cy * H)
        size = int(r * H)
        half = max(size // 2, 1)
        x1 = max(cx_i - half, 0)
        x2 = min(cx_i + half, W)
        y1 = max(cy_i - half, 0)
        y2 = min(cy_i + half, H)
        if x2 > x1 and y2 > y1:
            masks[idx, y1:y2, x1:x2] = 1.0
    return masks


def compute_gt_roi_targets(
    gt_mask: torch.Tensor,
    roi_box_masks: torch.Tensor,
    min_pixels: float = 4.0,
) -> torch.Tensor:
    """Helper for optional positive-only Gate 2 ROI supervision: returns [B, K] binary overlap targets."""
    wt = (gt_mask[:, 0].float() > 0.5).float()
    overlap = torch.einsum("bhw,khw->bk", wt, roi_box_masks.to(wt.device))
    return (overlap >= min_pixels).float()


def compute_calibrated_roi_alpha(
    scores: torch.Tensor,
    k: int,
    tau: float = 0.68,
    temp: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per-sample calibrated ROI localization reliability gate:
      p_top = mean(sigmoid(topk_logits)) in (0, 1)
      cert  = 1 - H(softmax(logits)) / log(K) in [0, 1]
      conf  = p_top * (0.5 + 0.5 * cert) in (0, 1)
      alpha = sigmoid(temp * (conf - tau)) in (0, 1)
    """
    scores_f = torch.clamp(scores.float(), -10.0, 10.0)
    K = scores_f.shape[1]
    k_eff = min(k, K)

    topk_vals, topk_idx = torch.topk(scores_f, k=k_eff, dim=1)
    topk_w = torch.softmax(topk_vals, dim=1)
    weights = torch.zeros_like(scores_f)
    weights.scatter_(1, topk_idx, topk_w)

    p_top = torch.sigmoid(topk_vals).mean(dim=1)
    q = torch.softmax(scores_f, dim=1)
    entropy = -(q * torch.log(q.clamp(min=1e-6))).sum(dim=1)
    max_ent = math.log(max(K, 2))
    cert = torch.clamp(1.0 - entropy / max_ent, 0.0, 1.0)

    conf = p_top * (0.5 + 0.5 * cert)
    alpha = torch.sigmoid(temp * (conf - tau)).view(-1, 1, 1, 1)
    return weights, alpha, conf


# =============================================================================
# 2. Numerically Stable Windowed Multi-Scale RetNet Blocks
# =============================================================================
class GroupNorm1dPerHead(nn.Module):
    def __init__(self, num_heads: int, channels_per_head: int, eps: float = 1e-5):
        super().__init__()
        self.gn = nn.GroupNorm(
            num_groups=num_heads,
            num_channels=num_heads * channels_per_head,
            eps=eps,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, T, Cph = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(B, H * Cph, T)
        x = self.gn(x)
        return x.view(B, H, Cph, T).permute(0, 1, 3, 2).contiguous()


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    return x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, window_size, window_size)


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    BnW, C, Wh, Ww = windows.shape
    nH, nW = H // window_size, W // window_size
    B = BnW // (nH * nW)
    x = windows.view(B, nH, nW, C, Wh, Ww).permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.view(B, C, H, W)


def build_swin_same_region_mask(H: int, W: int, window_size: int, shift_size: int, device) -> Optional[torch.Tensor]:
    if shift_size == 0 or H <= window_size or W <= window_size:
        return None
    img_mask = torch.zeros((1, 1, H, W), device=device)
    cnt = 0
    h_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    w_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    for hs in h_slices:
        for ws in w_slices:
            img_mask[:, :, hs, ws] = cnt
            cnt += 1
    rolled = torch.roll(img_mask, shifts=(-shift_size, -shift_size), dims=(2, 3))
    mask_windows = window_partition(rolled, window_size).view(-1, window_size * window_size)
    return (mask_windows.unsqueeze(1) == mask_windows.unsqueeze(2)).float()


class MultiScaleRetention2DWindowedV2(nn.Module):
    def __init__(
        self,
        in_ch: int,
        num_heads: int = 4,
        qk_dim: int = 64,
        window_size: int = 8,
        shift_size: int = 0,
        downsample: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert in_ch % num_heads == 0, f"in_ch={in_ch} must be divisible by num_heads={num_heads}"
        assert 0 <= shift_size < window_size
        self.h = num_heads
        self.qk_dim = qk_dim
        self.v_dim = 2 * qk_dim
        self.downsample = downsample
        self.window_size = window_size
        self.shift_size = shift_size

        self.pre_norm = nn.GroupNorm(num_groups=num_heads, num_channels=in_ch, eps=1e-5)
        self.w_q = nn.Conv1d(in_ch, self.h * self.qk_dim, 1, bias=False)
        self.w_k = nn.Conv1d(in_ch, self.h * self.qk_dim, 1, bias=False)
        self.w_v = nn.Conv1d(in_ch, self.h * self.v_dim, 1, bias=False)
        self.w_g = nn.Conv1d(in_ch, in_ch, 1, bias=True)
        self.w_o = nn.Conv1d(self.h * self.v_dim, in_ch, 1, bias=False)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm_per_head = GroupNorm1dPerHead(num_heads, self.v_dim)

        i = torch.arange(num_heads, dtype=torch.float32)
        gamma = 1.0 - torch.pow(2.0, -(5.0 + i))
        self.register_buffer("gamma", gamma.view(1, num_heads, 1, 1))

        self.pool = nn.AvgPool2d(downsample, downsample) if downsample > 1 else nn.Identity()
        self.upsample = (
            nn.Upsample(scale_factor=downsample, mode="bilinear", align_corners=False)
            if downsample > 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_in = self.pool(x)
        _, _, h0, w0 = x_in.shape

        pad_h = (self.window_size - h0 % self.window_size) % self.window_size
        pad_w = (self.window_size - w0 % self.window_size) % self.window_size
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x_in, (0, pad_w, 0, pad_h))
        _, _, h, w = x_in.shape

        eff_shift = self.shift_size if (h > self.window_size and w > self.window_size) else 0
        if eff_shift > 0:
            x_in = torch.roll(x_in, shifts=(-eff_shift, -eff_shift), dims=(2, 3))
            same_mask = build_swin_same_region_mask(h, w, self.window_size, eff_shift, x.device)
        else:
            same_mask = None

        windows = window_partition(x_in, self.window_size)
        BnW, _, Wh, Ww = windows.shape
        Tw = Wh * Ww
        y = windows.view(BnW, C, Tw)
        y_n = self.pre_norm(y)

        q = self.w_q(y_n)
        k = self.w_k(y_n)
        v = self.w_v(y_n)
        g = torch.sigmoid(self.w_g(y_n))

        def to_heads(t: torch.Tensor, d: int) -> torch.Tensor:
            return t.view(BnW, self.h, d, Tw).permute(0, 1, 3, 2).contiguous()

        q = to_heads(q, self.qk_dim)
        k = to_heads(k, self.qk_dim)
        v = to_heads(v, self.v_dim)

        q = F.normalize(q.float(), p=2, dim=-1)
        k = F.normalize(k.float(), p=2, dim=-1)
        scores = torch.matmul(q, k.transpose(-1, -2)) * 4.0

        idx = torch.arange(Tw, device=x.device)
        dist = (idx.view(1, 1, Tw, 1) - idx.view(1, 1, 1, Tw)).abs().float()
        D = torch.pow(self.gamma, dist)
        D = D / torch.clamp(D.sum(dim=-1, keepdim=True).sqrt(), min=1.0)

        R = scores * D.to(scores.dtype)
        if same_mask is not None:
            nW = (h // Wh) * (w // Ww)
            mask_exp = same_mask.unsqueeze(0).repeat(BnW // nW, 1, 1, 1).view(BnW, 1, Tw, Tw).to(R.dtype)
            R = R * mask_exp

        R = R / torch.clamp(R.abs().sum(dim=-1, keepdim=True), min=1.0)

        out = torch.matmul(R.float(), v.float()).to(v.dtype)
        out = self.norm_per_head(out)
        out = out.permute(0, 1, 3, 2).contiguous().view(BnW, self.h * self.v_dim, Tw)

        out = self.w_o(out) * g
        out = self.dropout(out)
        out = out + y

        out = out.view(BnW, C, Wh, Ww)
        x_merged = window_reverse(out, self.window_size, h, w)
        if eff_shift > 0:
            x_merged = torch.roll(x_merged, shifts=(eff_shift, eff_shift), dims=(2, 3))
        if pad_h > 0 or pad_w > 0:
            x_merged = x_merged[:, :, :h0, :w0]

        out_up = self.upsample(x_merged)
        if out_up.shape[-2:] != (H, W):
            out_up = F.interpolate(out_up, size=(H, W), mode="bilinear", align_corners=False)
        return out_up


class RetentionConv2dV2(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        qk_dim: int = 64,
        window_size: int = 8,
        shift_size: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.ret = MultiScaleRetention2DWindowedV2(
            in_ch=channels,
            num_heads=num_heads,
            qk_dim=qk_dim,
            window_size=window_size,
            shift_size=shift_size,
            downsample=1,
            dropout=dropout,
        )
        self.norm = nn.InstanceNorm2d(channels, affine=True, track_running_stats=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.ret(x)))


# =============================================================================
# 3. Backbone Building Blocks, Presence Head, ROI Scorer & Boundary Refiner
# =============================================================================
class ConvINReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, ks: int = 3, stride: int = 1, pad: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, ks, stride, pad, bias=False)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True, track_running_stats=False)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.relu(self.norm(self.conv(x))))


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResUNetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = ConvINReLU(in_ch, out_ch, dropout=dropout)
        self.conv2 = ConvINReLU(out_ch, out_ch, dropout=dropout)
        self.se = SEBlock(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.conv2(self.conv1(x))) + self.skip(x)


class ResUNetBlockRetV3(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout: float = 0.0,
        ret_heads: int = 4,
        ret_qkdim: int = 64,
        window: int = 8,
        shift: int = 0,
    ):
        super().__init__()
        self.conv1 = ConvINReLU(in_ch, out_ch, dropout=dropout)
        self.conv2 = RetentionConv2dV2(
            out_ch,
            num_heads=ret_heads,
            qk_dim=ret_qkdim,
            window_size=window,
            shift_size=shift,
            dropout=dropout,
        )
        self.se = SEBlock(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.conv2(self.conv1(x))) + self.skip(x)


class PerSampleROIScorer(nn.Module):
    """Per-sample ROI localization scorer using AvgPool + MaxPool."""

    def __init__(self, in_ch: int):
        super().__init__()
        mid = max(in_ch // 2, 32)
        self.net = nn.Sequential(
            nn.Linear(in_ch * 2, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, 1),
        )

    def forward(self, roi_feat: torch.Tensor) -> torch.Tensor:
        avg_p = F.adaptive_avg_pool2d(roi_feat, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(roi_feat, 1).flatten(1)
        return self.net(torch.cat([avg_p, max_p], dim=1)).squeeze(-1)


class PerSampleROIWinRetNet(nn.Module):
    def __init__(self, ret_module: nn.Module):
        super().__init__()
        self.ret = ret_module

    def forward(
        self,
        x: torch.Tensor,
        centers: List[Tuple[float, float]],
        ratios: List[float],
        weights: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.zeros_like(x)
        active_k = (weights.max(dim=0).values > 1e-6).nonzero(as_tuple=False).flatten().tolist()
        for k in active_k:
            cx, cy = centers[k]
            r = ratios[k]
            roi_feat, (x1, x2, y1, y2) = extract_roi_with_coord(x, cx, cy, r)
            if roi_feat.shape[-1] < 4 or roi_feat.shape[-2] < 4:
                roi_feat = F.interpolate(roi_feat, size=(4, 4), mode="bilinear", align_corners=False)
            roi_out = self.ret(roi_feat)
            roi_out = F.interpolate(roi_out, size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False)
            w_k = weights[:, k].view(-1, 1, 1, 1).to(roi_out.dtype)
            out[:, :, y1:y2, x1:x2] = out[:, :, y1:y2, x1:x2] + w_k * roi_out
        return out


class SlicePresenceHead(nn.Module):
    """Predicts per-slice presence logits [B, num_classes] using Avg + Max + Std pooling."""

    def __init__(self, in_ch: int, num_classes: int = 3):
        super().__init__()
        mid = max(in_ch // 2, 64)
        self.net = nn.Sequential(
            nn.Linear(in_ch * 3, mid),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(mid, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        avg_p = xf.mean(dim=(2, 3))
        max_p = xf.amax(dim=(2, 3))
        std_p = torch.sqrt(xf.var(dim=(2, 3), unbiased=False) + 1e-6)
        return self.net(torch.cat([avg_p, max_p, std_p], dim=1))


class MultiScaleBoundaryRefiner(nn.Module):
    """Lightweight residual multi-dilation refiner at 160x160 for small TC/ET boundaries."""

    def __init__(self, ch: int):
        super().__init__()
        self.dw1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, dilation=1, groups=ch, bias=False)
        self.dw2 = nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2, groups=ch, bias=False)
        self.pw = nn.Sequential(
            nn.Conv2d(ch * 2, ch, kernel_size=1, bias=False),
            nn.InstanceNorm2d(ch, affine=True),
            nn.ReLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.dw1(x), self.dw2(x)], dim=1)
        return x + self.gamma.to(x.dtype) * self.pw(y)


# =============================================================================
# 4. Main PGR-Net Core Model (UNetRetNet)
# =============================================================================
class UNetRetNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 4,
        num_classes: int = 3,
        base_ch: int = 32,
        retention_heads: int = 4,
        retention_dim: int = 64,
        retention_at: str = "all",
        dropout: float = 0.1,
        retention_window: int = 8,
        retention_shift: int = 4,
        ret_replace_at: Optional[List[str]] = None,
        use_roi_fallback: bool = True,
        htk_conf_threshold: Optional[float] = None,
        roi_json_path: str = "model/roi_candidates.json",
        tau_empty_cls: Tuple[float, float, float] = (0.40, 0.32, 0.28),
        tau_roi: float = 0.68,
        temp_empty: float = 8.0,
        temp_roi: float = 10.0,
        pos_fallback_drop: float = 0.20,
        max_bg_suppress: float = 2.5,
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()
        self.roi_prior = ROIPrior(roi_json_path, img_size=160)
        centers, ratios = self.roi_prior.get()
        self.num_rois = len(centers)
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        self.use_roi_fallback = use_roi_fallback
        self.k_e3 = min(5, self.num_rois)
        self.k_e4 = min(3, self.num_rois)

        if len(tau_empty_cls) != num_classes:
            tau_empty_cls = tuple([float(tau_empty_cls[0])] * num_classes)
        self.tau_empty_cls = tuple(float(v) for v in tau_empty_cls)
        self.tau_empty = float(self.tau_empty_cls[0])
        self.tau_roi = float(htk_conf_threshold) if htk_conf_threshold is not None else float(tau_roi)
        self.temp_empty = float(temp_empty)
        self.temp_roi = float(temp_roi)
        self.pos_fallback_drop = float(pos_fallback_drop)
        self.max_bg_suppress = float(max_bg_suppress)

        # Precomputed WinGS spatial priors (40, 20, 10) + binary ROI box masks (160)
        self.register_buffer("wings_basis_40", precompute_wings_basis(centers, ratios, 40, 40))
        self.register_buffer("wings_basis_20", precompute_wings_basis(centers, ratios, 20, 20))
        self.register_buffer("wings_basis_10", precompute_wings_basis(centers, ratios, 10, 10))
        self.register_buffer("roi_box_masks_160", precompute_roi_boxes_mask(centers, ratios, 160, 160))

        ch = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16]
        if ret_replace_at is None:
            ret_replace_at = ["enc3", "enc4", "bottleneck", "dec4", "dec3"]
        replace = set(ret_replace_at)

        shift_map = {
            "enc3": 0,
            "enc4": retention_shift,
            "bottleneck": retention_shift,
            "dec4": 0,
            "dec3": retention_shift,
        }

        def make_block(tag: str, in_c: int, out_c: int):
            if tag in replace:
                return ResUNetBlockRetV3(
                    in_c,
                    out_c,
                    dropout=dropout,
                    ret_heads=retention_heads,
                    ret_qkdim=retention_dim,
                    window=retention_window,
                    shift=shift_map.get(tag, 0),
                )
            return ResUNetBlock(in_c, out_c, dropout=dropout)

        self.enc1 = make_block("enc1", in_ch, ch[0])
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = make_block("enc2", ch[0], ch[1])
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = make_block("enc3", ch[1], ch[2])
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = make_block("enc4", ch[2], ch[3])
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = make_block("bottleneck", ch[3], ch[4])

        self.use_enc3_ret = retention_at in ("all", "enc3")
        self.use_enc4_ret = retention_at in ("all", "enc4")
        self.use_bott_ret = retention_at in ("all", "bottleneck")

        self.global_ret_e3 = (
            MultiScaleRetention2DWindowedV2(
                ch[2], retention_heads, retention_dim,
                window_size=retention_window, shift_size=retention_shift, downsample=2, dropout=dropout,
            )
            if self.use_enc3_ret
            else None
        )
        self.roi_retnet_e3 = (
            PerSampleROIWinRetNet(
                MultiScaleRetention2DWindowedV2(
                    ch[2], retention_heads, retention_dim,
                    window_size=8, shift_size=0, downsample=1, dropout=dropout,
                )
            )
            if self.use_enc3_ret
            else None
        )

        self.global_ret_e4 = (
            MultiScaleRetention2DWindowedV2(
                ch[3], retention_heads, retention_dim,
                window_size=retention_window, shift_size=retention_shift, downsample=2, dropout=dropout,
            )
            if self.use_enc4_ret
            else None
        )
        self.roi_retnet_e4 = (
            PerSampleROIWinRetNet(
                MultiScaleRetention2DWindowedV2(
                    ch[3], retention_heads, retention_dim,
                    window_size=8, shift_size=0, downsample=1, dropout=dropout,
                )
            )
            if self.use_enc4_ret
            else None
        )

        self.global_ret_bott = (
            MultiScaleRetention2DWindowedV2(
                ch[4], retention_heads, retention_dim,
                window_size=retention_window, shift_size=0, downsample=1, dropout=dropout,
            )
            if self.use_bott_ret
            else None
        )

        self.lambda_wings_e3 = nn.Parameter(torch.tensor(0.5))
        self.lambda_wings_e4 = nn.Parameter(torch.tensor(0.5))
        self.lambda_wings_bott = nn.Parameter(torch.tensor(0.5))

        # Gate 1: Slice Lesion-Presence Heads (fused across e3, e4, bottleneck)
        self.presence_e3 = SlicePresenceHead(ch[2], num_classes=num_classes)
        self.presence_e4 = SlicePresenceHead(ch[3], num_classes=num_classes)
        self.presence_bott = SlicePresenceHead(ch[4], num_classes=num_classes)

        # Gate 2: Conditional Per-Sample ROI Localization Scorers
        self.roi_scorer_e3 = PerSampleROIScorer(ch[2])
        self.roi_scorer_e4 = PerSampleROIScorer(ch[3])

        # Bounded per-class empty-slice background suppression & learnable intra-ROI-box skip floors
        self.bg_suppress_raw = nn.Parameter(torch.full((1, num_classes, 1, 1), -1.2))
        self.skip_in_floor_e2 = nn.Parameter(torch.tensor(-1.73))
        self.skip_in_floor_e1 = nn.Parameter(torch.tensor(-1.73))

        self.up4 = nn.ConvTranspose2d(ch[4], ch[3], 2, 2)
        self.dec4 = make_block("dec4", ch[4], ch[3])
        self.up3 = nn.ConvTranspose2d(ch[3], ch[2], 2, 2)
        self.dec3 = make_block("dec3", ch[3], ch[2])
        self.up2 = nn.ConvTranspose2d(ch[2], ch[1], 2, 2)
        self.dec2 = make_block("dec2", ch[2], ch[1])
        self.up1 = nn.ConvTranspose2d(ch[1], ch[0], 2, 2)
        self.dec1 = make_block("dec1", ch[1], ch[0])

        self.boundary_refiner = MultiScaleBoundaryRefiner(ch[0])
        self.out_conv = nn.Conv2d(ch[0], num_classes, 1)

        # Coarse decoder heads used for high-res ROI-only skip refinement (and optional deep supervision)
        self.ds_dec3 = nn.Conv2d(ch[2], num_classes, 1)
        self.ds_dec2 = nn.Conv2d(ch[1], num_classes, 1)

        self.last_roi_logits: Dict[str, torch.Tensor] = {}
        self.last_presence_logits: Dict[str, torch.Tensor] = {}
        self.last_route_stats: Dict[str, float] = {}

    def _score_rois(self, feat: torch.Tensor, scorer: PerSampleROIScorer) -> torch.Tensor:
        centers, ratios = self.roi_prior.get()
        scores_list = []
        for (cx, cy), r in zip(centers, ratios):
            rf, _ = extract_roi_with_coord(feat, cx, cy, r)
            if rf.shape[-1] < 4 or rf.shape[-2] < 4:
                rf = F.interpolate(rf, size=(4, 4), mode="bilinear", align_corners=False)
            scores_list.append(scorer(rf))
        return torch.stack(scores_list, dim=1)

    def _build_wings(self, weights: torch.Tensor, basis: torch.Tensor, target_hw) -> torch.Tensor:
        M = torch.einsum("bk,kchw->bchw", weights.float(), basis.float())
        if M.shape[-2:] != target_hw:
            M = F.interpolate(M, size=target_hw, mode="bilinear", align_corners=False)
        return torch.clamp(M, 0.0, 1.0)

    def _apply_pos_fallback_dropout(self, a_roi: torch.Tensor) -> torch.Tensor:
        if not self.use_roi_fallback:
            return torch.ones_like(a_roi)
        if self.training and self.pos_fallback_drop > 0.0:
            keep = (
                torch.rand((a_roi.shape[0], 1, 1, 1), device=a_roi.device) >= self.pos_fallback_drop
            ).to(a_roi.dtype)
            return a_roi * keep
        return a_roi

    def _build_roi_box_mask(self, weights: torch.Tensor, target_hw) -> torch.Tensor:
        sel = (weights > 0).float()
        m = torch.einsum("bk,khw->bhw", sel, self.roi_box_masks_160.float()).clamp(0.0, 1.0).unsqueeze(1)
        m = F.avg_pool2d(m, kernel_size=7, stride=1, padding=3)
        if m.shape[-2:] != target_hw:
            m = F.interpolate(m, size=target_hw, mode="bilinear", align_corners=False)
        return m.clamp(0.0, 1.0)

    def _build_refined_skip_mask(
        self,
        m_box: torch.Tensor,
        coarse_wt_logits: torch.Tensor,
        dilate_k: int,
        floor_param: nn.Parameter,
    ) -> torch.Tensor:
        p_wt = torch.sigmoid(coarse_wt_logits.detach().float())
        p_dil = F.max_pool2d(p_wt, kernel_size=dilate_k, stride=1, padding=dilate_k // 2)
        if p_dil.shape[-2:] != m_box.shape[-2:]:
            p_dil = F.interpolate(p_dil, size=m_box.shape[-2:], mode="bilinear", align_corners=False)
        r_in = torch.sigmoid(floor_param.float())
        m_skip = m_box.float() * (r_in + (1.0 - r_in) * p_dil)
        return m_skip.clamp(0.0, 1.0).to(m_box.dtype)

    def forward(self, x: torch.Tensor):
        centers, ratios = self.roi_prior.get()
        tau_wt = float(self.tau_empty_cls[0])
        tau_vec = torch.tensor(self.tau_empty_cls, device=x.device, dtype=torch.float32).view(1, self.num_classes)

        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2)

        # --- Stage e3 (40x40): 3-Mode Decoupled Routing ---
        pres_e3 = self.presence_e3(e3)
        p_wt_e3 = torch.sigmoid(pres_e3[:, 0])
        g_wt_e3 = torch.sigmoid(self.temp_empty * (p_wt_e3 - tau_wt)).view(-1, 1, 1, 1)

        scores_e3 = self._score_rois(e3, self.roi_scorer_e3)
        w_e3, a_roi_e3, conf_e3 = compute_calibrated_roi_alpha(
            scores_e3, self.k_e3, tau=self.tau_roi, temp=self.temp_roi
        )
        a_roi_e3_eff = self._apply_pos_fallback_dropout(a_roi_e3)

        if self.use_enc3_ret:
            M_e3 = self._build_wings(w_e3, self.wings_basis_40, e3.shape[-2:]).to(e3.dtype)
            lam3 = torch.sigmoid(self.lambda_wings_e3).to(e3.dtype)
            e3_roi = e3 * (1.0 + lam3 * M_e3) + self.roi_retnet_e3(e3, centers, ratios, w_e3)
            e3_pos_glob = e3 + self.global_ret_e3(e3)
            w_empty_3 = (1.0 - g_wt_e3).to(e3.dtype)
            w_pos_fb_3 = (g_wt_e3 * (1.0 - a_roi_e3_eff)).to(e3.dtype)
            w_roi_3 = (g_wt_e3 * a_roi_e3_eff).to(e3.dtype)
            e3 = w_empty_3 * e3 + w_pos_fb_3 * e3_pos_glob + w_roi_3 * e3_roi

        p3 = self.pool3(e3)
        e4 = self.enc4(p3)

        # --- Stage e4 (20x20): 3-Mode Decoupled Routing ---
        pres_e4 = self.presence_e4(e4)
        p_wt_e4 = torch.sigmoid(pres_e4[:, 0])
        g_wt_e4 = torch.sigmoid(self.temp_empty * (p_wt_e4 - tau_wt)).view(-1, 1, 1, 1)

        scores_e4 = self._score_rois(e4, self.roi_scorer_e4)
        w_e4, a_roi_e4, conf_e4 = compute_calibrated_roi_alpha(
            scores_e4, self.k_e4, tau=self.tau_roi, temp=self.temp_roi
        )
        a_roi_e4_eff = self._apply_pos_fallback_dropout(a_roi_e4)

        M_20 = self._build_wings(w_e4, self.wings_basis_20, e4.shape[-2:]).to(e4.dtype)
        M_40 = self._build_wings(w_e4, self.wings_basis_40, e3.shape[-2:]).to(e3.dtype)
        M_box_160 = self._build_roi_box_mask(w_e4, e1.shape[-2:]).to(e1.dtype)
        M_box_80 = F.interpolate(
            M_box_160.float(), size=e2.shape[-2:], mode="bilinear", align_corners=False
        ).to(e2.dtype)

        if self.use_enc4_ret:
            lam4 = torch.sigmoid(self.lambda_wings_e4).to(e4.dtype)
            e4_roi = e4 * (1.0 + lam4 * M_20) + self.roi_retnet_e4(e4, centers, ratios, w_e4)
            e4_pos_glob = e4 + self.global_ret_e4(e4)
            w_empty_4 = (1.0 - g_wt_e4).to(e4.dtype)
            w_pos_fb_4 = (g_wt_e4 * (1.0 - a_roi_e4_eff)).to(e4.dtype)
            w_roi_4 = (g_wt_e4 * a_roi_e4_eff).to(e4.dtype)
            e4 = w_empty_4 * e4 + w_pos_fb_4 * e4_pos_glob + w_roi_4 * e4_roi

        p4 = self.pool4(e4)
        b = self.bottleneck(p4)

        # --- Anatomically Monotonic Slice Presence Gate (WT >= TC >= ET for 3-class brain tumor) ---
        pres_bott = self.presence_bott(b)
        pres_fused = 0.20 * pres_e3 + 0.35 * pres_e4 + 0.45 * pres_bott
        p_raw = torch.sigmoid(pres_fused.float())
        if self.num_classes == 3:
            p_wt_m = p_raw[:, 0]
            p_tc_m = torch.minimum(p_raw[:, 1], p_wt_m)
            p_et_m = torch.minimum(p_raw[:, 2], p_tc_m)
            p_cls = torch.stack([p_wt_m, p_tc_m, p_et_m], dim=1)
        else:
            p_cls = p_raw

        g_cls = torch.sigmoid(self.temp_empty * (p_cls - tau_vec))
        g_wt_final = g_cls[:, 0].view(-1, 1, 1, 1)

        # High-confidence ROI skip gate:
        #   Mode C (High-Conf ROI)        -> a_skip -> 1 -> ALL 4 skips transmit ONLY ROI
        #   Mode B (Lesion-Present Global)-> a_skip -> 0 -> ALL 4 skips transmit 100% full-slice
        alpha_dec = (g_wt_final * a_roi_e4_eff).to(b.dtype)

        if self.use_bott_ret:
            b_glob = b + self.global_ret_bott(b)
            M_10 = self._build_wings(w_e4, self.wings_basis_10, b.shape[-2:]).to(b.dtype)
            lamb = torch.sigmoid(self.lambda_wings_bott).to(b.dtype)
            b_roi = b_glob * (1.0 + lamb * M_10)
            b = alpha_dec * b_roi + (1.0 - alpha_dec) * b_glob

        # --- Decoder Stage 4 & 3 (RetNet blocks + ROI-Only Skips e4, e3) ---
        a_skip = alpha_dec
        e4_skip = e4 * (1.0 - a_skip + a_skip * M_20)
        up4 = self.up4(b) * (1.0 - a_skip + a_skip * M_20)
        d4 = self.dec4(torch.cat([up4, e4_skip], dim=1))

        e3_skip = e3 * (1.0 - a_skip + a_skip * M_40)
        up3 = self.up3(d4) * (1.0 - a_skip + a_skip * M_40)
        d3 = self.dec3(torch.cat([up3, e3_skip], dim=1))
        ds3_logits = self.ds_dec3(d3)

        # --- Decoder Stage 2 (80x80): High-Conf ROI-Only Skip Connection for e2 ---
        M_80_skip = self._build_refined_skip_mask(
            M_box_80, ds3_logits[:, 0:1], dilate_k=7, floor_param=self.skip_in_floor_e2
        )
        e2_skip = e2 * (1.0 - a_skip + a_skip * M_80_skip)
        d2 = self.dec2(torch.cat([self.up2(d3), e2_skip], dim=1))
        ds2_logits = self.ds_dec2(d2)

        # --- Decoder Stage 1 (160x160): High-Conf ROI-Only Skip Connection for e1 ---
        M_160_skip = self._build_refined_skip_mask(
            M_box_160, ds2_logits[:, 0:1], dilate_k=11, floor_param=self.skip_in_floor_e1
        )
        e1_skip = e1 * (1.0 - a_skip + a_skip * M_160_skip)
        d1 = self.dec1(torch.cat([self.up1(d2), e1_skip], dim=1))
        d1 = self.boundary_refiner(d1)
        raw_out = self.out_conv(d1)

        # Mode A Empty-Slice Soft Background Suppression (per-class bounded max=2.5)
        beta_bg = self.max_bg_suppress * torch.sigmoid(self.bg_suppress_raw)
        empty_gate = (1.0 - g_cls).view(-1, self.num_classes, 1, 1).to(raw_out.dtype)
        out = raw_out - beta_bg.to(raw_out.dtype) * empty_gate

        self.last_roi_logits = {"e3": scores_e3, "e4": scores_e4}
        self.last_presence_logits = {"e3": pres_e3, "e4": pres_e4, "bott": pres_bott, "fused": pres_fused}
        with torch.no_grad():
            is_empty = p_cls[:, 0] < tau_wt
            is_pos_fb = (~is_empty) & (conf_e4 < self.tau_roi)
            is_roi = (~is_empty) & (conf_e4 >= self.tau_roi)
            self.last_route_stats = {
                "r_empty": float(is_empty.float().mean().item()),
                "r_pos_fb": float(is_pos_fb.float().mean().item()),
                "r_roi": float(is_roi.float().mean().item()),
                "a_skip_pos": float(a_skip[~is_empty].mean().item()) if (~is_empty).any() else 0.0,
                "rin_e2": float(torch.sigmoid(self.skip_in_floor_e2).item()),
                "rin_e1": float(torch.sigmoid(self.skip_in_floor_e1).item()),
                "beta_wt": float(beta_bg[0, 0, 0, 0].item()),
                "beta_tc": float(beta_bg[0, 1, 0, 0].item()) if self.num_classes > 1 else 0.0,
                "beta_et": float(beta_bg[0, 2, 0, 0].item()) if self.num_classes > 2 else 0.0,
            }

        if self.training and self.deep_supervision:
            aux2 = F.interpolate(ds2_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
            aux3 = F.interpolate(ds3_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return out, aux2, aux3
        return out


# =============================================================================
# 5. Factory & Optional Complexity Profiler (Drop-in Compatible)
# =============================================================================
def build_unet_retnet(
    in_ch: int = 4,
    num_classes: int = 3,
    base_ch: int = 32,
    retention_heads: int = 4,
    retention_dim: int = 64,
    retention_at: str = "all",
    dropout: float = 0.1,
    retention_window: int = 8,
    retention_shift: int = 4,
    ret_replace_at: Optional[List[str]] = None,
    use_roi_fallback: bool = True,
    htk_conf_threshold: Optional[float] = None,
    roi_json_path: str = "model/roi_candidates.json",
    deep_supervision: bool = False,
) -> UNetRetNet:
    return UNetRetNet(
        in_ch=in_ch,
        num_classes=num_classes,
        base_ch=base_ch,
        retention_heads=retention_heads,
        retention_dim=retention_dim,
        retention_at=retention_at,
        dropout=dropout,
        retention_window=retention_window,
        retention_shift=retention_shift,
        ret_replace_at=ret_replace_at,
        use_roi_fallback=use_roi_fallback,
        htk_conf_threshold=htk_conf_threshold,
        roi_json_path=roi_json_path,
        deep_supervision=deep_supervision,
    )


def profile_model(
    model: nn.Module,
    input_shape=(4, 160, 160),
    device="cuda",
    batch_size: int = 1,
):
    if parameter_count is None or FlopCountAnalysis is None:
        print("[profile] fvcore not installed, skipping FLOPs profile.")
        return None, None

    model = model.to(device).eval()
    dummy = torch.randn(batch_size, *input_shape, device=device)
    params = parameter_count(model)[""]
    with torch.no_grad():
        _ = model(dummy)
    flops_ana = FlopCountAnalysis(model, dummy)
    flops_total = flops_ana.total()

    print("==== Model Profile ====")
    print(f"Input: (B={batch_size}, C={input_shape[0]}, H={input_shape[1]}, W={input_shape[2]})")
    print(f"Params: {params / 1e6:.2f}M ({params:,})")
    print(f"FLOPs: {flops_total / 1e9:.3f}G ({int(flops_total):,}) per forward")
    return params, flops_total


if __name__ == "__main__":
    model = UNetRetNet(
        in_ch=4,
        num_classes=3,
        base_ch=32,
        retention_heads=4,
        retention_dim=64,
        retention_at="all",
        dropout=0.1,
        retention_window=8,
        retention_shift=4,
        ret_replace_at=["enc3", "enc4", "bottleneck", "dec4", "dec3"],
        use_roi_fallback=True,
    ).to("cpu")
    params = sum(p.numel() for p in model.parameters())
    print(f"Params: {params:,} ({params / 1e6:.2f}M)")
    x = torch.randn(2, 4, 160, 160)
    y = model(x)
    print(f"Output shape: {tuple(y.shape)} | Route stats: {model.last_route_stats}")
    profile_model(model, input_shape=(4, 160, 160), device="cpu", batch_size=1)
