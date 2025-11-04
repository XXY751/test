#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys

print(f"脚本使用的 Python 解释器是: {sys.executable}")
_DEFAULT_THREADS = "8"
os.environ.setdefault("OPENBLAS_NUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("OMP_NUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("MKL_NUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("NUMEXPR_NUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", _DEFAULT_THREADS)
os.environ.setdefault("BLIS_NUM_THREADS", _DEFAULT_THREADS)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from typing import Optional, Dict, Any, List, Tuple

# (DDP 导入已移除)

import sklearn
from packaging import version

# 线程限制兜底
try:
    from threadpoolctl import threadpool_limits
except Exception:
    from contextlib import contextmanager


    @contextmanager
    def threadpool_limits(limits=None):
        yield

from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, f1_score,
    normalized_mutual_info_score as NMI,
    adjusted_rand_score as ARI,
    silhouette_score,
    calinski_harabasz_score as CH,
    roc_auc_score, average_precision_score,
)

# 可选：UMAP
try:
    import umap

    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

# GP (贝叶斯优化用)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator  # 用于控制横轴刻度密度
from scipy.stats import kurtosis
import warnings
from sklearn.exceptions import ConvergenceWarning
import pandas as pd  # 平滑处理

# ========= 你项目里的配置和模型 =========
from config import Config
from models import CNNBranch, TransformerBranch, MambaBranch, _SVDDHead

# ======================================

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# (DDP 工具函数 setup_ddp, cleanup_ddp 已移除)

# ---------------- Utils ----------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _downsample_idx(n: int, max_points: int) -> np.ndarray:
    if n <= max_points: return np.arange(n, dtype=int)
    return np.linspace(0, n - 1, num=max_points, dtype=int)


def auto_tsne_perplexity(n_samples: int) -> int:
    return int(max(30, min(120, n_samples // 200)))


# ---------- 统一输出目录与保存工具 ----------
def _resolve_out_dir(cfg: Config) -> str:
    # 优先使用 Config.OUT_DIR（若不存在则用 "results"）
    out_dir = getattr(cfg, "OUT_DIR", None) or "results"
    ensure_dir(out_dir)
    return out_dir


def _join(out_dir: str, name: str) -> str:
    return os.path.join(out_dir, name)


def _savefig(out_dir: str, fname: str):
    path = _join(out_dir, fname)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVE] {path}")


def _np_save(out_dir: str, fname: str, arr: np.ndarray):
    path = _join(out_dir, fname)
    np.save(path, arr)
    print(f"[SAVE] {path}")


def _np_savez(out_dir: str, fname: str, **kwargs):
    path = _join(out_dir, fname)
    np.savez(path, **kwargs)
    print(f"[SAVE] {path}")


# ---------------- IO ----------------
def load_processed_windows(cfg: Config) -> np.ndarray:
    path = os.path.join("npy/data__Ball_Screw_Hor._mV_g_LatterHalf.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}. Please run preprocessing first.")
    x = np.load(path)
    if x.dtype != np.float32: x = x.astype(np.float32)
    if x.ndim == 2:
        x = np.expand_dims(x, axis=1)
    elif x.ndim == 3 and x.shape[2] == 1:
        x = np.transpose(x, (0, 2, 1))
    elif x.ndim != 3 or x.shape[1] != 1:
        raise ValueError(f"Unsupported data shape: {x.shape}. Expect (N, 1, L).")
    L = x.shape[-1]
    if cfg.WINDOW_SIZE != L:
        print(f"[INFO] Detected window length {L}, override WINDOW_SIZE={cfg.WINDOW_SIZE} -> {L}")
        cfg.WINDOW_SIZE = L
    print(f"[OK] Loaded windows: {x.shape} (N,1,L) dtype={x.dtype}")
    return x


def load_optional_labels(cfg: Config) -> Optional[np.ndarray]:
    p = os.path.join(cfg.DATA_DIR, "labels.npy")
    if os.path.exists(p):
        y = np.load(p)
        print(f"[OK] Loaded labels: {y.shape}, classes={np.unique(y)}")
        return y
    print("[INFO] No labels.npy found. Will run unsupervised visualization only.")
    return None


# ---------------- 传统特征 & OCSVM 打分 ----------------
def extract_traditional_features(windows: np.ndarray) -> np.ndarray:
    w = windows.squeeze(1)
    rms = np.sqrt(np.mean(w ** 2, axis=1))
    peak = np.max(np.abs(w), axis=1)
    curt = kurtosis(w, axis=1, fisher=True, bias=False)
    return np.vstack([rms, peak, curt]).T.astype(np.float32)


def ocsvm_scores(train_features: np.ndarray, all_features: np.ndarray, nu: float, gamma: float) -> np.ndarray:
    with threadpool_limits(limits=Config.BLAS_THREADS):
        oc = OneClassSVM(nu=nu, kernel="rbf", gamma=gamma).fit(train_features)
        return -oc.decision_function(all_features).astype(np.float32)


# ---------------- 手写 DeepSVDD ----------------
@torch.no_grad()
def _estimate_center(model: nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    zs = []
    for (x,) in loader:
        x = x.to(device)
        z = model(x)
        zs.append(z)
    c = torch.cat(zs, dim=0).mean(dim=0)
    eps = 1e-6
    c[(c.abs() < eps)] = eps * c[(c.abs() < eps)].sign()
    return c.detach()


def _plot_deepsvdd_training(loss_hist: List[float], R2_hist: List[float], tag: str, out_dir: str):
    epochs = np.arange(1, len(loss_hist) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, loss_hist, label="Loss")
    plt.xlabel("Epoch");
    plt.ylabel("Loss")
    plt.title(f"DeepSVDD Training Loss - {tag}")
    plt.grid(True, alpha=0.3);
    plt.legend()
    _savefig(out_dir, f"deepsvdd_{tag}_loss.png")

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, R2_hist, label="R^2")
    plt.xlabel("Epoch");
    plt.ylabel("R^2")
    plt.title(f"DeepSVDD Training Radius^2 - {tag}")
    plt.grid(True, alpha=0.3);
    plt.legend()
    _savefig(out_dir, f"deepsvdd_{tag}_radius2.png")

    _np_save(out_dir, f"deepsvdd_{tag}_loss.npy", np.array(loss_hist, dtype=np.float32))
    _np_save(out_dir, f"deepsvdd_{tag}_radius2.npy", np.array(R2_hist, dtype=np.float32))


def deep_svdd_scratch_scores(train_features: np.ndarray,
                             all_features: np.ndarray,
                             nu: float = 0.2,
                             epochs: int = 100,
                             lr: float = 1e-3,
                             batch_size: int = 128,
                             hidden: List[int] = [128],
                             weight_decay: float = 1e-4,
                             device: Optional[str] = None,
                             return_outside_only: bool = False,
                             tag: str = "DeepSVDD",
                             out_dir: str = "results") -> np.ndarray:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    x_tr = torch.from_numpy(train_features.astype(np.float32)).to(device)
    x_all = torch.from_numpy(all_features.astype(np.float32)).to(device)
    D = x_tr.shape[1]
    model = _SVDDHead(in_dim=D, hidden=hidden).to(device)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    loader_c = DataLoader(TensorDataset(x_tr), batch_size=min(batch_size, len(x_tr)), shuffle=False)
    c = _estimate_center(model, loader_c, device)

    loader = DataLoader(TensorDataset(x_tr), batch_size=batch_size, shuffle=True, drop_last=False)
    R2 = torch.tensor(0.0, device=device)
    loss_hist: List[float] = []
    R2_hist: List[float] = []

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0;
        n = 0;
        all_dist = []
        for (xb,) in loader:
            opt.zero_grad(set_to_none=True)
            z = model(xb)
            d2 = ((z - c) ** 2).sum(dim=1)
            loss_hinge = torch.relu(d2 - R2)
            loss = R2 + (1.0 / max(nu, 1e-6)) * loss_hinge.mean()
            loss.backward();
            opt.step()
            running += loss.item() * len(xb);
            n += len(xb)
            all_dist.append(d2.detach())
        with torch.no_grad():
            d_all = torch.cat(all_dist, dim=0)
            q = torch.quantile(d_all, 1 - nu)
            R2 = q.clamp_min(0.0)
        loss_epoch = running / max(1, n)
        loss_hist.append(float(loss_epoch));
        R2_hist.append(float(R2.item()))
        if (ep % 10 == 0) or (ep == epochs):
            print(f"[DeepSVDD-{tag}] Epoch {ep}/{epochs}  Loss={loss_epoch:.6f}  R^2={R2.item():.6f}")

    _plot_deepsvdd_training(loss_hist, R2_hist, tag, out_dir)

    model.eval()
    with torch.no_grad():
        z_all = model(x_all)
        d2_all = ((z_all - c) ** 2).sum(dim=1)
        scores = torch.relu(d2_all - R2) if return_outside_only else d2_all
    return scores.detach().cpu().numpy().astype(np.float32)


# ---------------- 可视化 & 评测 ----------------
def visualize_embedding(features: np.ndarray, title: str, labels: Optional[np.ndarray],
                        method: str, out_dir: str):
    feats_std = StandardScaler().fit_transform(features)
    with threadpool_limits(limits=Config.BLAS_THREADS):
        feats_pca = PCA(n_components=min(50, feats_std.shape[1]), whiten=True).fit_transform(feats_std)

    if method == "tsne":
        perplexity = auto_tsne_perplexity(feats_pca.shape[0])
        print(f"[INFO] t-SNE({title}) perplexity={perplexity} ...")
        tsne_kwargs = {
            'n_components': 2,
            'perplexity': max(5, min(perplexity, feats_pca.shape[0] - 1)),
            'init': 'pca', 'random_state': Config.SEED, 'metric': 'cosine',
            ('n_iter' if version.parse(sklearn.__version__) < version.parse("1.5") else 'max_iter'): 2000
        }
        try:
            with threadpool_limits(limits=Config.BLAS_THREADS):
                embed = TSNE(**tsne_kwargs).fit_transform(feats_pca)
        except Exception as e:
            print(f"[WARN] t-SNE failed: {e}, falling back to PCA viz")
            embed = feats_pca[:, :2]
    elif method == "umap" and HAS_UMAP:
        n_neighbors = min(100, max(15, len(feats_pca) // 200))
        print(f"[INFO] UMAP({title}) n_neighbors={n_neighbors} ...")
        with threadpool_limits(limits=Config.BLAS_THREADS):
            embed = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.05, metric='cosine',
                              random_state=Config.SEED).fit_transform(feats_pca)
    else:
        if method == "umap":
            print("[INFO] umap-learn not installed, skip UMAP.")
        return

    plt.figure(figsize=(8, 7))
    cmap = 'tab10' if labels is not None else 'viridis'
    scatter_c = labels if labels is not None else np.arange(len(embed))
    plt.scatter(embed[:, 0], embed[:, 1], c=scatter_c, cmap=cmap, s=6)
    cb = plt.colorbar();
    cb.set_label("Class Label" if labels is not None else "Window Index")
    plt.title(f"{method.upper()} (cosine) - {title}")
    plt.grid(True, alpha=0.3)
    out = f"{method}_{title.replace(' ', '_')}.png"
    _savefig(out_dir, out)


def quantitative_scores(features: np.ndarray, labels: Optional[np.ndarray], title: str) -> Dict[str, Any]:
    feats_std = StandardScaler().fit_transform(features)
    metrics: Dict[str, Any] = {}
    with threadpool_limits(limits=Config.BLAS_THREADS):
        km = KMeans(n_clusters=10, n_init='auto', random_state=Config.SEED)
        metrics["CH"] = float(CH(feats_std, km.fit_predict(feats_std)))
    print(f"[{title}] CH Score: {metrics['CH']:.2f}")

    if labels is not None:
        X_tr, X_te, y_tr, y_te = train_test_split(feats_std, labels, test_size=0.5, random_state=Config.SEED,
                                                  stratify=labels)
        with threadpool_limits(limits=Config.BLAS_THREADS):
            knn = KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(X_tr, y_tr)
            metrics["kNN_Acc"] = float(accuracy_score(y_te, knn.predict(X_te)))
            n_cls = len(np.unique(labels))
            km2 = KMeans(n_clusters=n_cls, n_init='auto', random_state=Config.SEED)
            pred = km2.fit_predict(feats_std)
            metrics["NMI"] = float(NMI(labels, pred))
            metrics["ARI"] = float(ARI(labels, pred))
            metrics["Silhouette_cos"] = float(silhouette_score(feats_std, labels, metric="cosine"))
        print(f"[{title}] kNN Acc: {metrics['kNN_Acc'] * 100:.2f}% | NMI: {metrics['NMI']:.3f} | "
              f"ARI: {metrics['ARI']:.3f} | Silhouette: {metrics['Silhouette_cos']:.3f}")
    return metrics


# --------- 统一结果曲线绘制（去掉“HI”） ----------
def plot_scores_per_method(scores: Dict[str, np.ndarray], n_train_samples: int,
                           max_points: int, out_dir: str):
    SMOOTHING_WINDOW = 50

    for name, sc_data in scores.items():
        sc_series = pd.Series(sc_data)
        sc_smooth = sc_series.rolling(window=SMOOTHING_WINDOW, min_periods=1, center=True).mean().to_numpy()

        train_scores_smooth = sc_smooth[:n_train_samples]
        if len(train_scores_smooth) > 1 and np.std(train_scores_smooth) > 1e-6:
            thresh = np.mean(train_scores_smooth) + 3.0 * np.std(train_scores_smooth)
        else:
            thresh = np.quantile(sc_smooth, 0.95)
            print(f"[WARN] Not enough train data for threshold stats for '{name}'. Using 95th percentile as fallback.")

        alarm_idx = np.where(sc_smooth[n_train_samples:] > thresh)[0]
        first_alarm = (alarm_idx[0] + n_train_samples) if len(alarm_idx) > 0 else -1

        safe = name.lower().replace(" ", "_").replace("/", "_")

        plot_data_to_save = {
            'raw_scores': sc_data.astype(np.float32),
            'smooth_scores': sc_smooth.astype(np.float32),
            'threshold_value': np.array([thresh], dtype=np.float32),
            'first_alarm_index': np.array([first_alarm], dtype=np.int32),
            'smoothing_window': np.array([SMOOTHING_WINDOW], dtype=np.int32),
            'train_samples_count': np.array([n_train_samples], dtype=np.int32)
        }
        _np_savez(out_dir, f"{safe}_score_plot_data.npz", **plot_data_to_save)

        # ======== 全生命周期图 ========
        idx = _downsample_idx(len(sc_data), max_points)
        # y_raw = sc_data[idx] # <-- 已移除
        y_smooth = sc_smooth[idx]
        x = idx

        plt.figure(figsize=(10, 4))
        # plt.plot(x, y_raw, linewidth=1.0, alpha=0.3, label="Raw Score") # <-- 已移除
        plt.plot(x, y_smooth, linewidth=2.0, label=f"Score_smooth (Window={SMOOTHING_WINDOW})")
        plt.axhline(y=thresh, linestyle='--', label="Threshold")

        if first_alarm != -1 and first_alarm <= x.max():
            plt.axvline(x=first_alarm, linestyle=':', alpha=0.7)
            y_text_pos = thresh + (np.max(y_smooth) - np.min(y_smooth)) * 0.05
            plt.text(first_alarm + len(sc_data) * 0.01, y_text_pos,
                     f"Alarm @ {first_alarm}", ha='left', weight='bold')

        plt.title(f"Anomaly Score (Full Lifecycle) - {name}")
        plt.xlabel("Window Index (Time Step)");
        plt.ylabel("Anomaly Score")
        plt.legend();
        plt.grid(True, alpha=0.3)
        _savefig(out_dir, f"{safe}_score_plot_full_lifecycle.png")

        # ======== 缩放图（小图） ========
        if first_alarm != -1:
            x_start_zoom = max(0, first_alarm - 100)
            x_end_zoom = min(len(sc_data), first_alarm + 100)

            x_zoom = np.arange(x_start_zoom, x_end_zoom)
            if len(x_zoom) > 0:
                # y_raw_zoom = sc_data[x_start_zoom:x_end_zoom] # <-- 已移除
                y_smooth_zoom = sc_smooth[x_start_zoom:x_end_zoom]

                plt.figure(figsize=(10, 4))
                # plt.plot(x_zoom, y_raw_zoom, linewidth=1.0, alpha=0.3, label="Raw Score") # <-- 已移除
                plt.plot(x_zoom, y_smooth_zoom, linewidth=2.0, label=f"Score_smooth (Window={SMOOTHING_WINDOW})")
                plt.axhline(y=thresh, linestyle='--', label="Threshold")
                plt.axvline(x=first_alarm, linestyle=':', alpha=0.7)

                # ========= 这里是“小图横坐标设置”的关键位置 =========
                # 1) 横轴范围：
                plt.xlim(x_start_zoom, x_end_zoom)
                # 2) 控制刻度密度（最多 8 个主刻度）：
                ax = plt.gca()
                ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
                # ==================================================

                y_range_zoom = max(1e-6, np.max(y_smooth_zoom) - np.min(y_smooth_zoom))
                plt.text(first_alarm + (x_end_zoom - x_start_zoom) * 0.01,
                         thresh + y_range_zoom * 0.05,
                         f"Alarm @ {first_alarm}", ha='left', weight='bold')

                plt.title(f"Anomaly Score (Zoom around Alarm @ {first_alarm}) - {name}")
                plt.xlabel("Window Index (Time Step)");
                plt.ylabel("Anomaly Score")
                plt.legend();
                plt.grid(True, alpha=0.3)
                _savefig(out_dir, f"{safe}_score_plot_zoom_alarm.png")


def plot_comparison_charts(scores: Dict[str, np.ndarray], metrics: Dict[str, Dict[str, float]],
                           labels: Optional[np.ndarray], feats_std_dict: Dict[str, np.ndarray],
                           max_points: int, out_dir: str):
    plt.figure(figsize=(16, 6))
    for name, sc_data in scores.items():
        idx = _downsample_idx(len(sc_data), max_points)
        plt.plot(idx, sc_data[idx], label=name, linewidth=2.0, alpha=0.9)
    plt.title("Anomaly Scores Comparison")
    plt.xlabel("Window Index");
    plt.ylabel("Anomaly Score")
    plt.legend();
    plt.grid(True, alpha=0.3)
    _savefig(out_dir, "anomaly_scores_comparison.png")

    feature_methods = list(metrics.keys())
    has_labels = labels is not None
    metric_order = ["kNN_Acc", "NMI", "ARI", "Silhouette_cos", "CH"] if has_labels else ["CH"]
    x = np.arange(len(feature_methods))
    width = 0.8 / len(metric_order)
    plt.figure(figsize=(14, 7))
    for i, m_key in enumerate(metric_order):
        vals = [metrics[meth].get(m_key, np.nan) for meth in feature_methods]
        plt.bar(x + i * width - (len(metric_order) - 1) * width / 2, vals, width=width,
                label=m_key, edgecolor="black")
    plt.xticks(x, feature_methods, rotation=15)
    plt.title("Quantitative Comparison of Feature Extractors")
    plt.ylabel("Score");
    plt.legend();
    plt.grid(True, axis='y', alpha=0.3)
    _savefig(out_dir, "metrics_barplot_comparison.png")


# ----------------———  OCSVM 超参优化  ———----------------
def _evaluate_with_params(feats_std: np.ndarray, train_idx: np.ndarray, labels: Optional[np.ndarray],
                          nu: float, gamma: float, use_auprc: bool = False) -> float:
    X_tr = feats_std[train_idx]
    with threadpool_limits(limits=Config.BLAS_THREADS):
        oc = OneClassSVM(nu=nu, kernel="rbf", gamma=gamma).fit(X_tr)
        scores = -oc.decision_function(feats_std).astype(np.float32)

    if labels is not None and len(np.unique(labels)) == 2:
        y_true = (labels == np.unique(labels)[1]).astype(int)
        try:
            return float(average_precision_score(y_true, scores) if use_auprc else roc_auc_score(y_true, scores))
        except Exception:
            pass

    train_scores = scores[train_idx]
    inlier_rate = (train_scores < np.quantile(train_scores, 1 - nu)).mean()
    penalty = -abs(inlier_rate - (1 - nu))
    spread = float(np.std(scores))
    sep = float(np.mean(np.sort(scores)[:len(scores) // 10]) - np.mean(np.sort(scores)[-len(scores) // 10:]))
    return float(0.6 * spread + 0.3 * (-sep) + 0.1 * penalty)


def plot_convergence(best_hist: List[float], method: str, tag: str, out_dir: str):
    xs = np.arange(1, len(best_hist) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(xs, best_hist, linewidth=2.0)
    plt.xlabel("Iteration / Eval");
    plt.ylabel("Best Objective")
    plt.title(f"{method.upper()} Convergence - {tag}")
    plt.grid(True, alpha=0.3)
    _savefig(out_dir, f"convergence_{method}_{tag}.png")


def _objective_supervised(params: np.ndarray, feats_std: np.ndarray, train_idx: np.ndarray,
                          labels: Optional[np.ndarray], use_auprc: bool) -> float:
    nu = float(params[0]);
    log10_g = float(params[1])
    nu = np.clip(nu, *Config.OCSVM_BOUNDS["nu"])
    log10_g = np.clip(log10_g, *Config.OCSVM_BOUNDS["log10_gamma"])
    gamma = 10.0 ** log10_g
    return _evaluate_with_params(feats_std, train_idx, labels, nu, gamma, use_auprc)


def _opt_pso(feats_std: np.ndarray, train_idx: np.ndarray, labels: Optional[np.ndarray],
             tag: str, use_auprc: bool, out_dir: str):
    np.random.seed(Config.SEED)
    lb = np.array([Config.OCSVM_BOUNDS["nu"][0], Config.OCSVM_BOUNDS["log10_gamma"][0]], dtype=float)
    ub = np.array([Config.OCSVM_BOUNDS["nu"][1], Config.OCSVM_BOUNDS["log10_gamma"][1]], dtype=float)
    N, I = Config.PSO_PARTICLES, Config.PSO_ITERS
    w, c1, c2 = Config.PSO_W, Config.PSO_C1, Config.PSO_C2

    X = np.random.uniform(lb, ub, size=(N, 2))
    V = np.zeros_like(X)
    pbest = X.copy()
    pbest_val = np.array([_objective_supervised(x, feats_std, train_idx, labels, use_auprc) for x in X])
    g_idx = int(np.argmax(pbest_val))
    gbest = pbest[g_idx].copy();
    gbest_val = pbest_val[g_idx]
    best_hist = [float(gbest_val)]

    for _ in range(I):
        r1, r2 = np.random.rand(N, 2), np.random.rand(N, 2)
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        X = np.clip(X + V, lb, ub)
        vals = np.array([_objective_supervised(x, feats_std, train_idx, labels, use_auprc) for x in X])
        improved = vals > pbest_val
        pbest[improved] = X[improved];
        pbest_val[improved] = vals[improved]
        g_idx = int(np.argmax(pbest_val))
        if pbest_val[g_idx] > gbest_val:
            gbest = pbest[g_idx].copy();
            gbest_val = pbest_val[g_idx]
        best_hist.append(float(gbest_val))
    plot_convergence(best_hist, "pso", tag, out_dir)
    return {"nu": float(gbest[0]), "gamma": float(10.0 ** gbest[1]), "obj": float(gbest_val)}, best_hist


def _opt_de(feats_std: np.ndarray, train_idx: np.ndarray, labels: Optional[np.ndarray],
            tag: str, use_auprc: bool, out_dir: str):
    np.random.seed(Config.SEED)
    lb = np.array([Config.OCSVM_BOUNDS["nu"][0], Config.OCSVM_BOUNDS["log10_gamma"][0]], dtype=float)
    ub = np.array([Config.OCSVM_BOUNDS["nu"][1], Config.OCSVM_BOUNDS["log10_gamma"][1]], dtype=float)
    POP, ITERS, F, CR = Config.DE_POP, Config.DE_ITERS, Config.DE_F, Config.DE_CR

    pop = np.random.uniform(lb, ub, size=(POP, 2))
    fitness = np.array([_objective_supervised(ind, feats_std, train_idx, labels, use_auprc) for ind in pop])
    best_idx = int(np.argmax(fitness));
    best = pop[best_idx].copy();
    best_val = fitness[best_idx]
    best_hist = [float(best_val)]

    for _ in range(ITERS):
        for i in range(POP):
            idxs = [j for j in range(POP) if j != i]
            a, b, c = pop[np.random.choice(idxs, 3, replace=False)]
            mutant = np.clip(a + F * (b - c), lb, ub)
            cross = np.random.rand(2) < CR
            trial = np.where(cross, mutant, pop[i])
            val = _objective_supervised(trial, feats_std, train_idx, labels, use_auprc)
            if val > fitness[i]:
                pop[i] = trial;
                fitness[i] = val
                if val > best_val:
                    best = trial.copy();
                    best_val = val
        best_hist.append(float(best_val))
    plot_convergence(best_hist, "de", tag, out_dir)
    return {"nu": float(best[0]), "gamma": float(10.0 ** best[1]), "obj": float(best_val)}, best_hist


def _expected_improvement(mu: np.ndarray, sigma: np.ndarray, best: float, xi: float = 0.01) -> np.ndarray:
    from scipy.stats import norm
    sigma = np.maximum(sigma, 1e-9)
    Z = (mu - best - xi) / sigma
    return (mu - best - xi) * norm.cdf(Z) + sigma * norm.pdf(Z)


def _opt_bayes(feats_std: np.ndarray, train_idx: np.ndarray, labels: Optional[np.ndarray],
               tag: str, use_auprc: bool, out_dir: str):
    np.random.seed(Config.SEED)
    lb, ub = Config.OCSVM_BOUNDS["nu"], Config.OCSVM_BOUNDS["log10_gamma"]
    INIT, ITERS = Config.BO_INIT, Config.BO_ITERS

    X_obs = np.column_stack([
        np.random.uniform(lb[0], lb[1], size=INIT),
        np.random.uniform(ub[0], ub[1], size=INIT)
    ])
    y_obs = np.array([_objective_supervised(x, feats_std, train_idx, labels, use_auprc) for x in X_obs])

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5) + WhiteKernel(
        noise_level=1e-2, noise_level_bounds=(1e-5, 1e1)
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  random_state=Config.SEED, n_restarts_optimizer=3)

    best_hist = [float(np.max(y_obs))]
    for _ in range(ITERS):
        gp.fit(X_obs, y_obs)
        grid_nu = np.linspace(lb[0], lb[1], 40)
        grid_g = np.linspace(ub[0], ub[1], 40)
        grid = np.array(np.meshgrid(grid_nu, grid_g)).reshape(2, -1).T
        rand = np.column_stack([
            np.random.uniform(lb[0], lb[1], size=200),
            np.random.uniform(ub[0], ub[1], size=200)
        ])
        cand = np.vstack([grid, rand])
        mu, sigma = gp.predict(cand, return_std=True)
        ei = _expected_improvement(mu, sigma, np.max(y_obs))
        x_next = cand[int(np.argmax(ei))]
        y_next = _objective_supervised(x_next, feats_std, train_idx, labels, use_auprc)
        X_obs = np.vstack([X_obs, x_next]);
        y_obs = np.append(y_obs, y_next)
        best_hist.append(float(np.max(y_obs)))
    best_idx = int(np.argmax(y_obs));
    best = X_obs[best_idx]
    plot_convergence(best_hist, "bayes", tag, out_dir)
    return {"nu": float(best[0]), "gamma": float(10.0 ** best[1]), "obj": float(np.max(y_obs))}, best_hist


# (新增：麻雀搜索算法)
def _opt_ssa(feats_std: np.ndarray, train_idx: np.ndarray, labels: Optional[np.ndarray],
             tag: str, use_auprc: bool, out_dir: str):
    """麻雀搜索算法 (SSA) 优化"""
    np.random.seed(Config.SEED)
    lb = np.array([Config.OCSVM_BOUNDS["nu"][0], Config.OCSVM_BOUNDS["log10_gamma"][0]], dtype=float)
    ub = np.array([Config.OCSVM_BOUNDS["nu"][1], Config.OCSVM_BOUNDS["log10_gamma"][1]], dtype=float)
    POP, ITERS = Config.SSA_POP, Config.SSA_ITERS
    PD_R, SD_R, ST = Config.SSA_PD_RATIO, Config.SSA_SD_RATIO, Config.SSA_ST
    D = 2  # 维度 (nu, log10_gamma)

    n_pd = int(POP * PD_R)  # 发现者数量
    n_sd = int(POP * SD_R)  # 警戒者数量

    X = np.random.uniform(lb, ub, size=(POP, D))
    fitness = np.array([_objective_supervised(ind, feats_std, train_idx, labels, use_auprc) for ind in X])

    gbest = X[np.argmax(fitness)].copy()
    gbest_val = np.max(fitness)
    best_hist = [float(gbest_val)]

    for t in range(ITERS):
        # 1. 按适应度排序
        sort_idx = np.argsort(fitness)[::-1]  # 降序，最优的在前
        X_sorted = X[sort_idx]
        fitness_sorted = fitness[sort_idx]

        gbest_t = X_sorted[0].copy()
        gbest_val_t = fitness_sorted[0]
        if gbest_val_t > gbest_val:
            gbest_val = gbest_val_t
            gbest = gbest_t.copy()

        # 2. 发现者（生产者）更新
        R2 = np.random.rand()
        for i in range(n_pd):
            alpha = np.random.rand(D)
            if R2 < ST:
                # 预警值较低，安全，广泛搜索
                X_sorted[i] = X_sorted[i] * (1.0 + alpha * 0.5)  # 简单放大
            else:
                # 预警值高，危险，随机飞
                X_sorted[i] = X_sorted[i] + np.random.randn(D) * 0.1

        # 3. 追随者（拾食者）更新
        for i in range(n_pd, POP):
            if i > (POP - n_pd) // 2 + n_pd:
                # 适应度差的追随者（饥饿），随机飞
                X_sorted[i] = np.random.uniform(lb, ub, size=D)
            else:
                # 适应度好的追随者，靠近最优发现者
                A = np.ones(D);
                A[np.random.rand(D) > 0.5] = -1.0
                X_sorted[i] = gbest_t + np.abs(X_sorted[i] - gbest_t) * A * 0.5

        # 4. 警戒者更新
        sd_indices = np.random.choice(POP, n_sd, replace=False)
        for i in sd_indices:
            f_i = fitness_sorted[i]
            if f_i > gbest_val_t:
                # 处在最优位置，靠近
                X_sorted[i] = gbest_t + np.random.randn(D) * np.abs(X_sorted[i] - gbest_t)
            elif f_i == gbest_val_t:
                # 在最优位置上（防止聚集），小扰动
                K = np.random.uniform(-1, 1)
                X_sorted[i] = X_sorted[i] + K * (np.abs(X_sorted[i] - X_sorted[-1]) / (f_i - fitness_sorted[-1] + 1e-6))

        # 边界处理和重新评估
        X = np.clip(X_sorted, lb, ub)
        fitness = np.array([_objective_supervised(ind, feats_std, train_idx, labels, use_auprc) for ind in X])

        # 更新全局最优
        best_idx_t = np.argmax(fitness)
        if fitness[best_idx_t] > gbest_val:
            gbest_val = fitness[best_idx_t]
            gbest = X[best_idx_t].copy()
        best_hist.append(float(gbest_val))

    plot_convergence(best_hist, "ssa", tag, out_dir)
    return {"nu": float(gbest[0]), "gamma": float(10.0 ** gbest[1]), "obj": float(gbest_val)}, best_hist


def optimize_ocsvm_hyperparams(feats_std: np.ndarray, train_idx: np.ndarray,
                               labels: Optional[np.ndarray], tag: str,
                               method: str, out_dir: str) -> Dict[str, float]:
    method = (method or Config.OCSVM_OPT_METHOD).lower()
    use_auprc = Config.BO_USE_AUPRC
    if method == "pso":
        best, _ = _opt_pso(feats_std, train_idx, labels, tag, use_auprc, out_dir)
    elif method == "de":
        best, _ = _opt_de(feats_std, train_idx, labels, tag, use_auprc, out_dir)
    elif method == "bayes":
        best, _ = _opt_bayes(feats_std, train_idx, labels, tag, use_auprc, out_dir)
    elif method == "ssa":  # <<< (新增：注册 SSA 算法)
        best, _ = _opt_ssa(feats_std, train_idx, labels, tag, use_auprc, out_dir)
    else:
        raise ValueError(f"Unknown method: {method}")
    print(
        f"[OCSVM-OPT-{method.upper()}-{tag}] best: nu={best['nu']:.4f}, gamma={best['gamma']:.6f}, obj={best['obj']:.6f}")
    return best


# ---------------- 训练 & 特征抽取 (恢复为单 GPU) ----------------
def build_scheduler(optimizer, cfg: Config, steps_per_epoch: int):
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=max(1, steps_per_epoch), T_mult=2)


def train_feature_extractor(model: nn.Module,
                            windows: np.ndarray,
                            cfg: Config,
                            epochs: int,
                            title: str
                            ) -> nn.Module:  # <-- 返回训练好的模型
    """
    (已恢复) 原始的单 GPU 训练函数。
    """
    if epochs <= 0:
        print(f"[INFO] Skip training {title} (epochs<=0).")
        return model

    device = torch.device(cfg.DEVICE);
    model.to(device)

    ntr = max(1, int(len(windows) * 0.2))

    # (已恢复) 原始的 DataLoader
    dataset = TensorDataset(torch.from_numpy(windows[:ntr]))
    loader = DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )

    opt = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.USE_AMP and device.type == "cuda"))
    sched = build_scheduler(opt, cfg, steps_per_epoch=len(loader))

    with torch.no_grad():
        model.eval()
        center_data = torch.from_numpy(windows[:cfg.BATCH_SIZE]).to(device)
        # (已恢复) LazyLinear 在这里第一次调用时自动初始化
        center = model(center_data).mean(dim=0).detach()

    model.train()  # 确保在循环开始前是训练模式

    for ep in range(1, epochs + 1):
        model.train()

        total_loss = 0.0
        for (inp,) in loader:
            inp = inp.to(device, non_blocking=True)  # non_blocking=True 配合 pin_memory
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.USE_AMP and device.type == "cuda")):
                out = model(inp)
                loss = ((out - center) ** 2).sum(dim=1).mean()

            scaler.scale(loss).backward()

            if cfg.GRAD_CLIP_NORM and cfg.GRAD_CLIP_NORM > 0:
                scaler.unscale_(opt)  # Unscale before clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)

            scaler.step(opt)
            scaler.update()

            if sched is not None: sched.step()
            total_loss += loss.item()

        avg = total_loss / max(1, len(loader))

        # (已恢复) 直接打印
        if (ep % 10 == 0) or (ep == epochs):
            print(f"[Train-{title}] Epoch {ep}/{epochs}   Loss: {avg:.6f}")

    return model  # <-- 返回训练好的模型


@torch.no_grad()
def extract_deep_features(model: nn.Module, x_all: torch.Tensor, cfg: Config) -> np.ndarray:
    """
    (已恢复) 原始的单 GPU 特征提取函数。
    """
    model.eval().to(cfg.DEVICE)
    feats = []

    # 使用 cfg.BATCH_SIZE，或者更大的推理 batch size
    infer_batch_size = cfg.BATCH_SIZE * 4
    print(f"[Inference] Extracting features using batch size {infer_batch_size}...")

    for i in range(0, len(x_all), infer_batch_size):
        batch = x_all[i:i + infer_batch_size].to(cfg.DEVICE)
        feats.append(model(batch).cpu())

    return torch.cat(feats, dim=0).numpy().astype(np.float32)


# ---------------- Main (恢复为单进程) ----------------
if __name__ == "__main__":
    cfg = Config()
    set_seed(cfg.SEED)
    ensure_dir(".")
    out_dir = _resolve_out_dir(cfg)  # <<< 统一结果输出目录

    windows = load_processed_windows(cfg)
    labels = load_optional_labels(cfg)
    x_all = torch.from_numpy(windows)
    ntr = max(1, int(len(windows) * 0.2))
    train_idx = np.arange(ntr, dtype=int)

    all_scores, all_metrics = {}, {}
    feats_std_dict: Dict[str, np.ndarray] = {}

    # === Traditional ===
    print("\n=== Branch: Traditional ===")
    feats_trad = extract_traditional_features(windows)
    feats_trad_std = StandardScaler().fit_transform(feats_trad)
    best_t = optimize_ocsvm_hyperparams(feats_trad_std, train_idx, labels, tag="Traditional",
                                        method=Config.OCSVM_OPT_METHOD, out_dir=out_dir)
    all_scores["Traditional-OCSVM(best)"] = ocsvm_scores(feats_trad_std[:ntr], feats_trad_std,
                                                         best_t["nu"], best_t["gamma"])
    if cfg.USE_DEEP_SVDD:
        svdd_deep = deep_svdd_scratch_scores(
            feats_trad_std[:ntr], feats_trad_std,
            nu=cfg.NU, epochs=cfg.DEEP_SVDD_EPOCHS, lr=cfg.DEEP_SVDD_LR,
            batch_size=cfg.DEEP_SVDD_BATCH, hidden=cfg.DEEP_SVDD_HIDDEN,
            weight_decay=cfg.DEEP_SVDD_WEIGHT_DECAY, device=cfg.DEVICE, tag="Traditional",
            out_dir=out_dir
        )
        all_scores["Traditional-DeepSVDD"] = svdd_deep
    visualize_embedding(feats_trad_std, "Traditional", labels, "tsne", out_dir)
    all_metrics["Traditional"] = quantitative_scores(feats_trad_std, labels, "Traditional")
    feats_std_dict["Traditional"] = feats_trad_std

    # === CNN ===
    print(f"\n=== Branch: CNN-only (epochs={cfg.EPOCHS_CNN}) ===")
    # (已恢复) 串行训练和推理
    model_cnn_base = CNNBranch(cfg)
    model_cnn = train_feature_extractor(model_cnn_base, windows, cfg, epochs=cfg.EPOCHS_CNN, title="CNN")
    feats_cnn = extract_deep_features(model_cnn, x_all, cfg)

    feats_cnn_std = StandardScaler().fit_transform(feats_cnn)
    best_c = optimize_ocsvm_hyperparams(feats_cnn_std, train_idx, labels, tag="CNN",
                                        method=Config.OCSVM_OPT_METHOD, out_dir=out_dir)
    all_scores["CNN-OCSVM(best)"] = ocsvm_scores(feats_cnn_std[:ntr], feats_cnn_std, best_c["nu"], best_c["gamma"])
    if cfg.USE_DEEP_SVDD:
        svdd_deep = deep_svdd_scratch_scores(
            feats_cnn_std[:ntr], feats_cnn_std, nu=cfg.NU, epochs=cfg.DEEP_SVDD_EPOCHS, lr=cfg.DEEP_SVDD_LR,
            batch_size=cfg.DEEP_SVDD_BATCH, hidden=cfg.DEEP_SVDD_HIDDEN,
            weight_decay=cfg.DEEP_SVDD_WEIGHT_DECAY, device=cfg.DEVICE, tag="CNN",
            out_dir=out_dir
        )
        all_scores["CNN-DeepSVDD"] = svdd_deep
    visualize_embedding(feats_cnn_std, "CNN", labels, "tsne", out_dir)
    all_metrics["CNN"] = quantitative_scores(feats_cnn_std, labels, "CNN")
    feats_std_dict["CNN"] = feats_cnn_std
    if labels is not None:
        from sklearn.linear_model import LogisticRegression

        feats_std = feats_cnn_std
        X_tr, X_te, y_tr, y_te = train_test_split(feats_std, labels, test_size=0.5, random_state=Config.SEED,
                                                  stratify=labels)
        with threadpool_limits(limits=Config.BLAS_THREADS):
            clf = LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        all_metrics["CNN"].update({"LP_Acc": float(accuracy_score(y_te, y_pred)),
                                   "LP_F1": float(f1_score(y_te, y_pred, average="macro"))})

    # === Transformer ===
    print(f"\n=== Branch: Transformer-only (epochs={cfg.EPOCHS_TFM}) ===")
    # (已恢复) 串行训练和推理
    model_tfm_base = TransformerBranch(cfg)
    model_tfm = train_feature_extractor(model_tfm_base, windows, cfg, epochs=cfg.EPOCHS_TFM, title="TFM")
    feats_tfm = extract_deep_features(model_tfm, x_all, cfg)

    feats_tfm_std = StandardScaler().fit_transform(feats_tfm)
    best_tfm = optimize_ocsvm_hyperparams(feats_tfm_std, train_idx, labels, tag="Transformer",
                                          method=Config.OCSVM_OPT_METHOD, out_dir=out_dir)
    all_scores["Transformer-OCSVM(best)"] = ocsvm_scores(feats_tfm_std[:ntr], feats_tfm_std,
                                                         best_tfm["nu"], best_tfm["gamma"])
    if cfg.USE_DEEP_SVDD:
        svdd_deep = deep_svdd_scratch_scores(
            feats_tfm_std[:ntr], feats_tfm_std, nu=cfg.NU, epochs=cfg.DEEP_SVDD_EPOCHS, lr=cfg.DEEP_SVDD_LR,
            batch_size=cfg.DEEP_SVDD_BATCH, hidden=cfg.DEEP_SVDD_HIDDEN,
            weight_decay=cfg.DEEP_SVDD_WEIGHT_DECAY, device=cfg.DEVICE, tag="Transformer",
            out_dir=out_dir
        )
        all_scores["Transformer-DeepSVDD"] = svdd_deep
    visualize_embedding(feats_tfm_std, "Transformer", labels, "tsne", out_dir)
    all_metrics["Transformer"] = quantitative_scores(feats_tfm_std, labels, "Transformer")
    feats_std_dict["Transformer"] = feats_tfm_std

    # === Mamba ===
    print(f"\n=== Branch: Mamba-only (epochs={cfg.EPOCHS_MMB}) ===")
    # (已恢复) 串行训练和推理
    model_mmb_base = MambaBranch(cfg)
    model_mmb = train_feature_extractor(model_mmb_base, windows, cfg, epochs=cfg.EPOCHS_MMB, title="Mamba")
    feats_mmb = extract_deep_features(model_mmb, x_all, cfg)

    feats_mmb_std = StandardScaler().fit_transform(feats_mmb)

    # =========== OCSVM 优化算法对比（针对 Mamba 特征） ===========
    print(f"\n--- [Mamba] Comparing OCSVM Optimization Methods ---")
    opt_methods_to_compare = ["pso", "de", "bayes", "ssa"]
    best_params_for_scoring = None
    default_method = Config.OCSVM_OPT_METHOD.lower()

    for method in opt_methods_to_compare:
        print(f"--- [Mamba] Running {method.upper()} Optimization ---")
        # 标签（tag）用于区分不同算法的收敛图
        current_best_params = optimize_ocsvm_hyperparams(
            feats_mmb_std, train_idx, labels,
            tag=f"Mamba_{method.upper()}",  # 例如: Mamba_PSO, Mamba_DE
            method=method,
            out_dir=out_dir
        )
        # 我们将使用在 config.py 中设定的默认方法的参数来进行后续打分
        if method == default_method:
            best_params_for_scoring = current_best_params

    # 如果默认方法不在对比列表中，则使用最后一个方法的结果
    if best_params_for_scoring is None:
        print(f"[WARN] Default method '{default_method}' not in comparison list. Using last result for scoring.")
        # (确保 current_best_params 在循环后仍然可用，它是最后一次循环的结果)
        best_params_for_scoring = current_best_params

    print(f"--- [Mamba] Using {default_method.upper()} params for final score ---")
    all_scores["Mamba-OCSVM(best)"] = ocsvm_scores(
        feats_mmb_std[:ntr], feats_mmb_std,
        best_params_for_scoring["nu"], best_params_for_scoring["gamma"]
    )
    # ======================= 对比结束 =======================

    if cfg.USE_DEEP_SVDD:
        svdd_deep = deep_svdd_scratch_scores(
            feats_mmb_std[:ntr], feats_mmb_std, nu=cfg.NU, epochs=cfg.DEEP_SVDD_EPOCHS, lr=cfg.DEEP_SVDD_LR,
            batch_size=cfg.DEEP_SVDD_BATCH, hidden=cfg.DEEP_SVDD_HIDDEN,
            weight_decay=cfg.DEEP_SVDD_WEIGHT_DECAY, device=cfg.DEVICE, tag="Mamba",
            out_dir=out_dir
        )
        all_scores["Mamba-DeepSVDD"] = svdd_deep
    visualize_embedding(feats_mmb_std, "Mamba", labels, "tsne", out_dir)
    all_metrics["Mamba"] = quantitative_scores(feats_mmb_std, labels, "Mamba")
    feats_std_dict["Mamba"] = feats_mmb_std

    # === 汇总对比 ===
    print("\n=== Final Comparison Visualization ===")
    plot_scores_per_method(all_scores, n_train_samples=ntr, max_points=cfg.PLOT_MAX_POINTS, out_dir=out_dir)
    plot_comparison_charts(all_scores, all_metrics, labels, feats_std_dict,
                           max_points=cfg.PLOT_MAX_POINTS, out_dir=out_dir)

    print(f"\n[Done] All analysis complete. Results saved under: {out_dir}")