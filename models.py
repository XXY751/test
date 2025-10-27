#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import numpy as np
from typing import List, Union, Dict

# Import Config untuk type-hinting dan mengakses parameter
from config import Config

# ---------------- Utils: Act & Norm ----------------
def _get_act(name: str):
    name = (name or "none").lower()
    if name == "relu": return nn.ReLU(inplace=True)
    if name == "gelu": return nn.GELU()
    if name == "silu": return nn.SiLU()
    return nn.Identity()

def _get_norm(name: str, num_features: int, is_1d: bool = True):
    name = (name or "none").lower()
    if name == "bn": return nn.BatchNorm1d(num_features) if is_1d else nn.BatchNorm2d(num_features)
    if name == "ln": return nn.GroupNorm(1, num_features)
    return nn.Identity()

# ---------------- Blocks ----------------
class ConvStem1D(nn.Module):
    def __init__(self, in_ch: int, out_channels: Union[int, List[int]],
                 kernels: Union[int, List[int]] = 7, strides: Union[int, List[int]] = 1,
                 dilations: Union[int, List[int]] = 1, norm: str = "bn", act: str = "silu",
                 dropout: float = 0.0, name_prefix: str = "Stem"):
        super().__init__()
        if isinstance(out_channels, int): out_channels = [out_channels]
        L = len(out_channels)

        def _to_list(v):
            return v if isinstance(v, list) else [v] * L

        kernels, strides, dilations = _to_list(kernels), _to_list(strides), _to_list(dilations)
        layers = []
        curr_in = in_ch
        for i in range(L):
            k, s, d = kernels[i], strides[i], dilations[i]
            pad = (k // 2) * d
            layers += [
                nn.Conv1d(curr_in, out_channels[i], k, stride=s, padding=pad, dilation=d, bias=False),
                _get_norm(norm, out_channels[i], True),
                _get_act(act)
            ]
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            curr_in = out_channels[i]
        self.net = nn.Sequential(*layers)
        self.out_channels = out_channels[-1]
        self.name_prefix = name_prefix

    def forward(self, x):
        return self.net(x)

class ResidualConv1DBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int = 7, stride: int = 1, dilation: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size, stride=stride, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.act1 = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size, stride=1, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.act2 = nn.SiLU()
        self.down = (nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
                     if (stride != 1 or c_in != c_out) else None)

    def forward(self, x):
        identity = self.down(x) if self.down is not None else x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.drop(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        return self.act2(out)

# ---------------- CNN Backbone ----------------
class DeepCNN(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.stem = ConvStem1D(cfg.CNN_STEM_IN_CH, cfg.CNN_STEM_OUT_CHANNELS,
                               cfg.CNN_STEM_KERNELS, cfg.CNN_STEM_STRIDES, cfg.CNN_STEM_DILATIONS,
                               cfg.CNN_STEM_NORM, cfg.CNN_STEM_ACT, cfg.CNN_STEM_DROPOUT, "CNN_Stem")
        in_c = self.stem.out_channels
        L = cfg.CNN_BLOCKS
        assert len(cfg.CNN_CHANNEL_PLAN) == L
        assert len(cfg.CNN_DILATION_SCHEDULE) == L
        blocks = []
        for i in range(L):
            out_c = cfg.CNN_CHANNEL_PLAN[i]
            stride_i = cfg.CNN_STRIDE_PATTERN[i % len(cfg.CNN_STRIDE_PATTERN)]
            dil_i = cfg.CNN_DILATION_SCHEDULE[i]
            blocks.append(ResidualConv1DBlock(in_c, out_c, cfg.CNN_KERNEL_SIZE, stride_i, dil_i, cfg.CNN_DROPOUT))
            in_c = out_c
        proj = [nn.Conv1d(in_c, cfg.CNN_D_MODEL, 1, bias=False),
                nn.BatchNorm1d(cfg.CNN_D_MODEL)] if in_c != cfg.CNN_D_MODEL else []
        self.backbone = nn.Sequential(*blocks, *proj)
        self.d_model = cfg.CNN_D_MODEL

    def forward(self, x):
        # 返回时序特征图 (B, C_cnn, T')
        return self.backbone(self.stem(x))

# ---------------- Positional Encoding ----------------
class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 50000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        # x: (B, T, D)
        T = x.size(1)
        return x + self.pe[:, :T, :]

# ---------------- 原有独立分支（保留以兼容） ----------------
class TransformerBranch(nn.Module):
    """原版（独立 stem）。保留以兼容旧用法。"""
    def __init__(self, cfg: Config):
        super().__init__()
        self.stem = ConvStem1D(cfg.TFM_STEM_IN_CH, cfg.TFM_STEM_OUT_CHANNELS,
                               cfg.TFM_STEM_KERNELS, cfg.TFM_STEM_STRIDES, cfg.TFM_STEM_DILATIONS,
                               cfg.TFM_STEM_NORM, cfg.TFM_STEM_ACT, cfg.TFM_STEM_DROPOUT, "TFM_Stem")
        stem_out = self.stem.out_channels
        self.pos_encoder = SinusoidalPE(d_model=cfg.TFM_D_MODEL)
        self.proj_in = nn.Conv1d(stem_out, cfg.TFM_D_MODEL, 1, bias=False) if stem_out != cfg.TFM_D_MODEL else nn.Identity()
        enc_layer = nn.TransformerEncoderLayer(d_model=cfg.TFM_D_MODEL, nhead=cfg.TFM_NHEAD,
                                               dim_feedforward=4 * cfg.TFM_D_MODEL, dropout=cfg.TFM_DROPOUT,
                                               activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.TFM_LAYERS)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.LazyLinear(2 * cfg.FEATURE_DIM), nn.GELU(),
            nn.LayerNorm(2 * cfg.FEATURE_DIM), nn.Dropout(cfg.DROPOUT),
            nn.Linear(2 * cfg.FEATURE_DIM, cfg.FEATURE_DIM)
        )

    def forward(self, x):
        x = self.proj_in(self.stem(x))          # (B, D_tfm, T')
        tokens = x.permute(0, 2, 1)             # (B, T', D_tfm)
        out = self.encoder(self.pos_encoder(tokens))
        feat = self.pool(out.permute(0, 2, 1)).squeeze(-1)
        return self.head(feat)

class CMambaBlock(nn.Module):
    def __init__(self, d_model: int, d_hidden: int = None, kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        self.d_hidden = d_model if d_hidden is None else d_hidden
        pad = kernel_size // 2
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size, padding=pad, groups=d_model, bias=False)
        self.in_proj = nn.Linear(d_model, 2 * self.d_hidden, bias=False)
        self.out_proj = nn.Linear(self.d_hidden, d_model, bias=False)
        self.act, self.norm, self.drop = nn.SiLU(), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, D)
        residual = x
        x_c = self.dw_conv(x.transpose(1, 2)).transpose(1, 2)
        u, v = self.in_proj(x_c).chunk(2, dim=-1)
        gated = self.act(u) * torch.tanh(v)
        return self.norm(self.drop(self.out_proj(gated)) + residual)

class MambaBranch(nn.Module):
    """原版（独立 stem）。保留以兼容旧用法。"""
    def __init__(self, cfg: Config):
        super().__init__()
        stem = ConvStem1D(cfg.MMB_STEM_IN_CH, cfg.MMB_STEM_OUT_CHANNELS,
                          cfg.MMB_STEM_KERNELS, cfg.MMB_STEM_STRIDES, cfg.MMB_STEM_DILATIONS,
                          cfg.MMB_STEM_NORM, cfg.MMB_STEM_ACT, cfg.MMB_STEM_DROPOUT, "MMB_Stem")
        self.stem = stem
        stem_out = stem.out_channels
        self.proj_in = nn.Conv1d(stem_out, cfg.MMB_D_MODEL, 1, bias=False) if stem_out != cfg.MMB_D_MODEL else nn.Identity()
        self.blocks = nn.Sequential(*[CMambaBlock(cfg.MMB_D_MODEL, dropout=cfg.MMB_DROPOUT) for _ in range(cfg.MMB_LAYERS)])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.LazyLinear(2 * cfg.FEATURE_DIM), nn.GELU(),
            nn.LayerNorm(2 * cfg.FEATURE_DIM), nn.Dropout(cfg.DROPOUT),
            nn.Linear(2 * cfg.FEATURE_DIM, cfg.FEATURE_DIM)
        )

    def forward(self, x):
        x = self.proj_in(self.stem(x))  # (B, D_mmb, T')
        tokens = x.permute(0, 2, 1)     # (B, T', D_mmb)
        out = self.blocks(tokens)       # (B, T', D_mmb)
        feat = self.pool(out.permute(0, 2, 1)).squeeze(-1)
        return self.head(feat)

class CNNBranch(nn.Module):
    """原版 CNN 分支（带自己的 head）。"""
    def __init__(self, cfg: Config):
        super().__init__()
        self.backbone = DeepCNN(cfg)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.LazyLinear(2 * cfg.FEATURE_DIM), nn.GELU(),
            nn.LayerNorm(2 * cfg.FEATURE_DIM), nn.Dropout(cfg.DROPOUT),
            nn.Linear(2 * cfg.FEATURE_DIM, cfg.FEATURE_DIM)
        )

    def forward(self, x):
        feat_map = self.backbone(x)                # (B, C_cnn, T')
        feat = self.pool(feat_map).squeeze(-1)     # (B, C_cnn) -> (B,)
        return self.head(feat)                     # (B, FEATURE_DIM)

# ---------------- DeepSVDD Head（保留） ----------------
class _SVDDHead(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int]):
        super().__init__()
        if not hidden:
            self.net = nn.Identity()
        else:
            layers: List[nn.Module] = []
            last = in_dim
            for h in hidden:
                layers += [nn.Linear(last, h, bias=True), nn.ReLU(inplace=True)]
                last = h
            layers += [nn.Linear(last, in_dim, bias=True)]
            self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# =========================================================
# ==============  串行堆叠：CNN → Transformer → Mamba  =====
# =========================================================

class TransformerOnFeatures(nn.Module):
    """
    吃 CNN 的特征图 (B, C_cnn, T')，不自带 stem。
    输出：
      - feat_tfm: (B, FEATURE_DIM)
      - tokens_tfm: (B, T', D_tfm)
    """
    def __init__(self, cfg: Config, in_channels_from_cnn: int):
        super().__init__()
        self.proj_in = nn.Conv1d(in_channels_from_cnn, cfg.TFM_D_MODEL, 1, bias=False) \
            if in_channels_from_cnn != cfg.TFM_D_MODEL else nn.Identity()
        self.pos_encoder = SinusoidalPE(d_model=cfg.TFM_D_MODEL)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.TFM_D_MODEL, nhead=cfg.TFM_NHEAD,
            dim_feedforward=4 * cfg.TFM_D_MODEL, dropout=cfg.TFM_DROPOUT,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.TFM_LAYERS)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.LazyLinear(2 * cfg.FEATURE_DIM), nn.GELU(),
            nn.LayerNorm(2 * cfg.FEATURE_DIM), nn.Dropout(cfg.DROPOUT),
            nn.Linear(2 * cfg.FEATURE_DIM, cfg.FEATURE_DIM)
        )

    def forward(self, feat_map_cnn: torch.Tensor):
        # feat_map_cnn: (B, C_cnn, T')
        x = self.proj_in(feat_map_cnn)            # (B, D_tfm, T')
        tokens = x.permute(0, 2, 1)               # (B, T', D_tfm)
        out = self.encoder(self.pos_encoder(tokens))  # (B, T', D_tfm)
        feat = self.pool(out.permute(0, 2, 1)).squeeze(-1)  # (B, D_tfm) -> pooled
        return self.head(feat), out

class MambaOnTokens(nn.Module):
    """
    吃 Transformer 的 token (B, T', D_tfm)。
    输出：
      - feat_mmb: (B, FEATURE_DIM)
      - tokens_mmb: (B, T', D_mmb)
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.to_mmb = nn.Linear(cfg.TFM_D_MODEL, cfg.MMB_D_MODEL, bias=False) \
            if cfg.TFM_D_MODEL != cfg.MMB_D_MODEL else nn.Identity()
        self.blocks = nn.Sequential(*[CMambaBlock(cfg.MMB_D_MODEL, dropout=cfg.MMB_DROPOUT) for _ in range(cfg.MMB_LAYERS)])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.LazyLinear(2 * cfg.FEATURE_DIM), nn.GELU(),
            nn.LayerNorm(2 * cfg.FEATURE_DIM), nn.Dropout(cfg.DROPOUT),
            nn.Linear(2 * cfg.FEATURE_DIM, cfg.FEATURE_DIM)
        )

    def forward(self, tokens_tfm: torch.Tensor):
        # tokens_tfm: (B, T', D_tfm)
        x = self.to_mmb(tokens_tfm)            # (B, T', D_mmb)
        out = self.blocks(x)                   # (B, T', D_mmb)
        feat = self.pool(out.permute(0, 2, 1)).squeeze(-1)  # (B, D_mmb)
        return self.head(feat), out

class StackedTriModel(nn.Module):
    """
    串行：CNN → TransformerOnFeatures → MambaOnTokens
    返回：
      {
        'feat_cnn': (B, FEATURE_DIM),
        'feat_tfm': (B, FEATURE_DIM),
        'feat_mmb': (B, FEATURE_DIM),
        'tokens_cnn': (B, T', C_cnn)      # 经过转置后给你 (B, T', C_cnn)
        'tokens_tfm': (B, T', D_tfm),
        'tokens_mmb': (B, T', D_mmb),
      }
    """
    def __init__(self, cfg: Config, detach_between_stages: bool = False, expose_tokens: bool = True):
        super().__init__()
        self.cfg = cfg
        self.detach_between_stages = detach_between_stages
        self.expose_tokens = expose_tokens

        # 1) CNN backbone（不带 head；head 我们在串行输出时自行做）
        self.cnn_backbone = DeepCNN(cfg)
        self.cnn_pool = nn.AdaptiveAvgPool1d(1)
        self.cnn_head = nn.Sequential(
            nn.LazyLinear(2 * cfg.FEATURE_DIM), nn.GELU(),
            nn.LayerNorm(2 * cfg.FEATURE_DIM), nn.Dropout(cfg.DROPOUT),
            nn.Linear(2 * cfg.FEATURE_DIM, cfg.FEATURE_DIM)
        )

        # 2) Transformer 在 CNN 特征图之上继续
        self.tfm_on_feat = TransformerOnFeatures(cfg, in_channels_from_cnn=self.cnn_backbone.d_model)

        # 3) Mamba 在 Transformer token 之上继续
        self.mmb_on_tokens = MambaOnTokens(cfg)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: (B, C_in, T)
        # --- CNN ---
        feat_map_cnn = self.cnn_backbone(x)                              # (B, C_cnn, T')
        feat_cnn = self.cnn_pool(feat_map_cnn).squeeze(-1)               # (B, C_cnn)
        feat_cnn = self.cnn_head(feat_cnn)                               # (B, FEATURE_DIM)

        # 梯度控制（可选）
        feat_map_for_tfm = feat_map_cnn.detach() if self.detach_between_stages else feat_map_cnn

        # --- Transformer on CNN ---
        feat_tfm, tokens_tfm = self.tfm_on_feat(feat_map_for_tfm)        # (B, FEATURE_DIM), (B, T', D_tfm)

        # 梯度控制（可选）
        tokens_for_mmb = tokens_tfm.detach() if self.detach_between_stages else tokens_tfm

        # --- Mamba on Transformer tokens ---
        feat_mmb, tokens_mmb = self.mmb_on_tokens(tokens_for_mmb)        # (B, FEATURE_DIM), (B, T', D_mmb)

        out: Dict[str, torch.Tensor] = {
            "feat_cnn": feat_cnn,
            "feat_tfm": feat_tfm,
            "feat_mmb": feat_mmb,
        }
        if self.expose_tokens:
            out["tokens_cnn"] = feat_map_cnn.permute(0, 2, 1)            # (B, T', C_cnn)
            out["tokens_tfm"] = tokens_tfm                                # (B, T', D_tfm)
            out["tokens_mmb"] = tokens_mmb                                # (B, T', D_mmb)
        return out
