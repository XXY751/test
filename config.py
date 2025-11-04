#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


# ---------------- Config ----------------
class Config:
    DATA_DIR = "./data"
    WINDOW_SIZE = 256
    FEATURE_DIM = 128
    DROPOUT = 0.1
    BATCH_SIZE = 32  # 注意：在 DDP 下，这是 *每张 GPU* 的 Batch Size

    # 训练轮次：CNN < TFM < MMB（配合结构强弱，进一步拉开性能）
    EPOCHS_CNN = 50
    EPOCHS_TFM = 200
    EPOCHS_MMB = 300

    LR = 8e-5
    WEIGHT_DECAY = 2e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    BLAS_THREADS = 8

    # --- DDP (分布式训练) 配置 ---
    DDP_MASTER_PORT = '12355'  # DDP通讯端口，可以随意设置一个未被占用的
    DDP_BACKEND = 'nccl'  # 适用于 NVIDIA GPU

    # ====== 传统基线提示 ======
    # ... (保持不变) ...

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

    # ---------------- CNN（2层 Stem） ----------------
    CNN_STEM_IN_CH = 1
    CNN_STEM_OUT_CHANNELS = [32, 64]  # <<< 2 层 (按您之前的要求修改)
    CNN_STEM_KERNELS = [11, 7]  # <<< 2 层
    CNN_STEM_STRIDES = [2, 1]  # <<< 2 层
    CNN_STEM_DILATIONS = [1, 1]  # <<< 2 层
    CNN_STEM_NORM = "bn"
    CNN_STEM_ACT = "silu"
    CNN_STEM_DROPOUT = 0.0

    CNN_BLOCKS = 9
    CNN_CHANNEL_PLAN = [
        96, 96, 128, 128, 128, 160, 160, 192, 192
    ]
    CNN_KERNEL_SIZE = 7
    CNN_STRIDE_PATTERN = [1, 1, 2]
    CNN_DILATION_SCHEDULE = [
        1, 1, 1, 1, 1, 2, 2, 2, 2
    ]
    CNN_DROPOUT = 0.18
    CNN_D_MODEL = 256

    # ---------------- Transformer（5层 Stem） ----------------
    TFM_STEM_IN_CH = 1
    TFM_STEM_OUT_CHANNELS = [64, 128, 256, 384, 384]  # <<< 5 层 (按您之前的要求修改)
    TFM_STEM_KERNELS = [11, 7, 5, 5, 3]  # <<< 5 层
    TFM_STEM_STRIDES = [2, 1, 1, 1, 1]  # <<< 5 层
    TFM_STEM_DILATIONS = [1, 1, 2, 2, 4]  # <<< 5 层
    TFM_STEM_NORM = "bn"
    TFM_STEM_ACT = "silu"
    TFM_STEM_DROPOUT = 0.0

    TFM_D_MODEL = 320
    TFM_NHEAD = 10
    TFM_LAYERS = 12
    TFM_DIM_FF = 4 * TFM_D_MODEL
    TFM_DROPOUT = 0.15

    # ---------------- Mamba-like（10层 Stem） ----------------
    MMB_STEM_IN_CH = 1
    MMB_STEM_OUT_CHANNELS = [64, 128, 128, 256, 256, 384, 384, 512, 512, 512]  # <<< 10 层 (按您之前的要求修改)
    MMB_STEM_KERNELS = [11, 7, 7, 5, 5, 3, 3, 3, 3, 3]  # <<< 10 层
    MMB_STEM_STRIDES = [2, 1, 1, 1, 1, 1, 1, 1, 1, 1]  # <<< 10 层
    MMB_STEM_DILATIONS = [1, 1, 2, 2, 4, 4, 4, 4, 4, 4]  # <<< 10 层
    MMB_STEM_NORM = "bn"
    MMB_STEM_ACT = "silu"
    MMB_STEM_DROPOUT = 0.0

    MMB_D_MODEL = 512
    MMB_LAYERS = 28
    MMB_DROPOUT = 0.15

    USE_AMP = True
    GRAD_CLIP_NORM = 1.0
    SCHEDULER = "cosine"

    # ===== OCSVM 超参优化配置 =====
    OCSVM_OPT_METHOD = "pso"  # "pso" | "de" | "bayes" | "ssa"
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

    # SSA (新增：麻雀搜索算法)
    SSA_POP = 20  # 种群大小
    SSA_ITERS = 50  # 迭代次数
    SSA_PD_RATIO = 0.2  # 发现者（生产者）比例
    SSA_SD_RATIO = 0.1  # 警戒者比例
    SSA_ST = 0.8  # 安全阈值

