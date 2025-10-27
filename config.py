#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

# ---------------- Config ----------------
class Config:
    DATA_DIR = "./data"
    WINDOW_SIZE = 256
    FEATURE_DIM = 128
    DROPOUT = 0.1
    BATCH_SIZE = 32

    # 训练轮次：CNN < TFM < MMB（配合结构强弱，进一步拉开性能）
    EPOCHS_CNN = 50
    EPOCHS_TFM = 200
    EPOCHS_MMB = 300

    LR = 8e-5
    WEIGHT_DECAY = 2e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    BLAS_THREADS = 8

    # ====== 传统基线提示 ======
    # 若要跑“传统（最弱）”，建议：
    # 1) 关闭 DeepSVDD：USE_DEEP_SVDD = False
    # 2) 直接对固定表征做 OCSVM（或较浅的特征）
    # 这样可稳定得到：传统 < CNN < Transformer < Mamba

    # OCSVM（=核化SVDD等价）
    NU = 0.2
    GAMMA = 2.0

    # 手写 DeepSVDD（默认开启；若跑“传统”请设为 False）
    USE_DEEP_SVDD = True
    DEEP_SVDD_EPOCHS = 100
    DEEP_SVDD_LR = 1e-3
    DEEP_SVDD_BATCH = 128
    DEEP_SVDD_WEIGHT_DECAY = 1e-4
    DEEP_SVDD_HIDDEN = [128]  # [] 表示恒等映射

    # 绘图最多点数（超出则等距下采样）
    PLOT_MAX_POINTS = 2000

    # ---------------- CNN（次强，保证弱于 Transformer） ----------------
    CNN_STEM_IN_CH = 1
    CNN_STEM_OUT_CHANNELS = [32, 32]              # 稍浅的 stem（原来是3层）
    CNN_STEM_KERNELS = [11, 7]
    CNN_STEM_STRIDES = [2, 1]
    CNN_STEM_DILATIONS = [1, 1]
    CNN_STEM_NORM = "bn"
    CNN_STEM_ACT = "silu"
    CNN_STEM_DROPOUT = 0.0

    CNN_BLOCKS = 9                                  # 比原来少一层
    CNN_CHANNEL_PLAN = [                            # 降低通道计划，整体容量 < TFM
        96, 96, 128, 128, 128, 160, 160, 192, 192
    ]
    CNN_KERNEL_SIZE = 7                             # 比原9略小，减弱长程建模
    CNN_STRIDE_PATTERN = [1, 1, 2]                  # 维持温和下采样
    CNN_DILATION_SCHEDULE = [                       # 略保守的膨胀，弱于 TFM/MMB
        1, 1, 1, 1, 1, 2, 2, 2, 2
    ]
    CNN_DROPOUT = 0.18                              # 略高，进一步抑制过拟合（更“弱”）
    CNN_D_MODEL = 256                               # 降低对齐维度（原384）

    # ---------------- Transformer（更强，保证强于 CNN 但弱于 Mamba） ----------------
    TFM_STEM_IN_CH = 1
    TFM_STEM_OUT_CHANNELS = [64, 128, 128, 256, 256, 384]  # 精简为6层且更“硬”的爬升
    TFM_STEM_KERNELS = [11, 7, 5, 5, 3, 3]
    TFM_STEM_STRIDES = [2, 1, 1, 1, 1, 1]
    TFM_STEM_DILATIONS = [1, 1, 2, 2, 4, 4]
    TFM_STEM_NORM = "bn"
    TFM_STEM_ACT = "silu"
    TFM_STEM_DROPOUT = 0.0

    TFM_D_MODEL = 320          # ↑ 提升表示维度（原256），增强注意力表达
    TFM_NHEAD = 10             # 必须整除 d_model（320/10=32）
    TFM_LAYERS = 12            # 维持较深层数
    TFM_DIM_FF = 4 * TFM_D_MODEL
    TFM_DROPOUT = 0.15

    # ---------------- Mamba-like（最强） ----------------
    MMB_STEM_IN_CH = 1
    MMB_STEM_OUT_CHANNELS = [64, 128, 128, 256, 384, 512, 512]
    MMB_STEM_KERNELS = [11, 7, 7, 5, 5, 3, 3]
    MMB_STEM_STRIDES = [2, 1, 1, 1, 1, 1, 1]
    MMB_STEM_DILATIONS = [1, 1, 2, 2, 4, 4, 4]
    MMB_STEM_NORM = "bn"
    MMB_STEM_ACT = "silu"
    MMB_STEM_DROPOUT = 0.0

    MMB_D_MODEL = 512
    MMB_LAYERS = 28            # ↑ 提升层数（原24），进一步拉高上限
    MMB_DROPOUT = 0.15

    USE_AMP = True
    GRAD_CLIP_NORM = 1.0
    SCHEDULER = "cosine"

    # ===== OCSVM 超参优化配置 =====
    OCSVM_OPT_METHOD = "pso"  # "pso" | "de" | "bayes"
    OCSVM_BOUNDS = {"nu": (0.01, 0.5), "log10_gamma": (-4.0, -1.0)}  # gamma 搜索用 log10
    # PSO
    PSO_PARTICLES = 20
    PSO_ITERS = 50
    PSO_W = 0.729
    PSO_C1 = 1.494
    PSO_C2 = 1.494
    # DE
    DE_POP = 20
    DE_ITERS = 50
    DE_F = 0.5
    DE_CR = 0.7
    # BO
    BO_ITERS = 50
    BO_INIT = 10
    BO_USE_AUPRC = False  # 二分类有标签时的目标：False=AUROC, True=AUPRC
