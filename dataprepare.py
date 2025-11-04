#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
读取并预处理 'sep=;' 风格的 CSV（首行 'sep=;'、实际分隔符为 ';'）：
- 递归扫描目录内 *.csv
- 自动处理首行 'sep=xxx' 提示，默认以 ';' 分隔
- 去除全空/无效列（如 'Unnamed: 9'）
- 目标列支持：
    1) 显式列名（--target_column "列名"）
    2) manual：在第一个有效 CSV 中交互式手动选择列
- 串接所有文件为单一长序列 -> 滑窗 -> 归一化
- 保存为 processed_windows.npy（可自定义）

用法示例：
  手动选择目标列：
    python dataprepare.py --data_dir ./data --target_column manual --window_size 256 --step 128
  指定列名：
    python dataprepare.py --data_dir ./data --target_column "Ball Screw Ver. [mV/g]"
"""

import os
import sys
import glob
import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------- 工具 ----------------
def log(msg: str):
    print(msg, flush=True)

def sanitize_filename(name: str) -> str:
    """
    将列名/任意字符串清洗为安全的文件名：
    - 去除首尾空白
    - 替换空白为下划线
    - 替换不安全字符（/ \ : * ? " < > | [ ] ( ) , ; = +）为下划线
    - 连续下划线压缩
    """
    import re
    s = str(name).strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[\/\\:\*\?\"<>\|\[\]\(\),;=+]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")

# ---------------- 配置 ----------------
@dataclass
class Config:
    DATA_DIR: str = "./data"
    FILE_GLOB: str = "*.csv"
    RECURSIVE: bool = True
    TARGET_COLUMN: str = "Bearing Main"   # 显式列名或 'manual'
    DROPNA: bool = True
    NORMALIZE: str = "minmax"       # zscore|minmax|none
    WINDOW_SIZE: int = 256
    STEP: int = 128
    VERBOSE: bool = True
    DATA_SAVE: str = "./npy"        # 保存目录

# ---------------- 文件发现 ----------------
def find_csv_files(data_dir: str, pattern: str, recursive: bool) -> List[str]:
    root = os.path.abspath(data_dir)
    search = os.path.join(root, "**", pattern) if recursive else os.path.join(root, pattern)
    files = sorted([f for f in glob.glob(search, recursive=recursive) if os.path.isfile(f)])
    return files

# ---------------- 读取一个 CSV（适配 sep=;） ----------------
def read_csv_with_sep_hint(path: str) -> pd.DataFrame:
    """
    识别首行 'sep=;' 的 Excel 风格 CSV，并以 ';' 做分隔。
    若首行无 'sep='，也会尝试以 ';' 解析。
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip()
    has_sep_hint = first.lower().startswith("sep=")
    sep = first.split("=", 1)[1] if has_sep_hint and "=" in first else ";"
    skiprows = 1 if has_sep_hint else 0

    df = pd.read_csv(path, sep=sep, engine="python", skiprows=skiprows)
    df = df.dropna(axis=1, how="all")  # 去掉全空列
    return df

# ---------------- 数值列候选收集 ----------------
def list_numeric_candidates(df: pd.DataFrame) -> List[Tuple[str, pd.Series, float]]:
    """
    返回候选数值列：(列名, 数值Series, 方差)
    - 排除名字含 time/timestamp/date 的列
    - 排除全 NaN
    """
    cands: List[Tuple[str, pd.Series, float]] = []
    for c in df.columns:
        c_lower = str(c).lower().strip()
        if any(k in c_lower for k in ["time", "timestamp", "date"]):
            continue
        col = pd.to_numeric(df[c], errors="coerce")
        if col.notna().sum() == 0:
            continue
        var = float(col.var(skipna=True)) if col.notna().sum() > 1 else 0.0
        cands.append((str(c).strip(), col, var))
    return cands

def prompt_user_choose_column(cands: List[Tuple[str, pd.Series, float]]) -> Optional[str]:
    """
    交互式选择列：打印候选清单，支持输入序号或列名，返回选择的列名。
    """
    if not cands:
        return None

    log("\n[手动选择目标列] 检测到以下候选数值列（已排除 time/timestamp/date）：")
    header = f"{'序号':<4} | {'列名':<40} | {'非NaN数量':>8} | {'方差':>12} | 示例值(前3个)"
    log(header)
    log("-" * len(header))

    for idx, (name, series, var) in enumerate(cands):
        sample_vals = series.dropna().astype(float).values[:3]
        sample_str = ", ".join([f"{v:.4g}" for v in sample_vals]) if sample_vals.size else "-"
        log(f"{idx:<4} | {name:<40} | {series.notna().sum():>8} | {var:>12.4g} | {sample_str}")

    while True:
        user = input("\n请输入要选择的【序号】或【列名】（回车取消）：").strip()
        if user == "":
            return None
        if user.isdigit():
            k = int(user)
            if 0 <= k < len(cands):
                return cands[k][0]
            else:
                log(f"[WARN] 非法序号：{user}")
                continue
        name_lookup = {n.lower(): n for (n, _, _) in cands}
        if user.lower() in name_lookup:
            return name_lookup[user.lower()]
        else:
            log(f"[WARN] 未找到列名：{user}，请重试。")

# ---------------- 滑窗与归一化 ----------------
def sliding_windows(x: np.ndarray, win: int, step: int) -> np.ndarray:
    if x.ndim != 1:
        raise ValueError(f"期望一维数组，得到 {x.shape}")
    n = x.shape[0]
    if n < win:
        return np.empty((0, win), dtype=x.dtype)
    num = 1 + (n - win) // step
    out = np.empty((num, win), dtype=x.dtype)
    start = 0
    for i in range(num):
        out[i] = x[start:start+win]
        start += step
    return out

def normalize_windows(wins: np.ndarray, mode: str) -> np.ndarray:
    if mode.lower() == "none" or wins.size == 0:
        return wins
    if mode.lower() == "zscore":
        mean = wins.mean(axis=1, keepdims=True)
        std = wins.std(axis=1, keepdims=True) + 1e-8
        return (wins - mean) / std
    if mode.lower() == "minmax":
        wmin = wins.min(axis=1, keepdims=True)
        wmax = wins.max(axis=1, keepdims=True)
        return (wins - wmin) / (wmax - wmin + 1e-8)
    raise ValueError(f"不支持的归一化方式：{mode}")

# ---------------- 主流程：加载 + 预处理 ----------------
def load_and_preprocess_data(cfg: Config) -> Tuple[np.ndarray, Optional[str]]:
    log("开始加载和预处理数据...")

    files = find_csv_files(cfg.DATA_DIR, cfg.FILE_GLOB, cfg.RECURSIVE)
    if cfg.VERBOSE:
        log(f"[DEBUG] CWD: {os.getcwd()}")
        log(f"[DEBUG] 数据目录: {os.path.abspath(cfg.DATA_DIR)}")
        log(f"[DEBUG] 匹配模式: {cfg.FILE_GLOB} | 递归: {cfg.RECURSIVE}")
        log(f"[DEBUG] 找到 {len(files)} 个 CSV")
        for f in files[:10]:
            log(f"  - {f}")
        if len(files) == 0:
            raise FileNotFoundError("未找到任何 CSV，请检查 --data_dir / --pattern")

    series_list: List[np.ndarray] = []
    chosen_col_name: Optional[str] = None

    # manual：先在第一个能解析的文件里让用户选择
    if cfg.TARGET_COLUMN.lower() == "manual":
        for fp in files:
            try:
                df0 = read_csv_with_sep_hint(fp)
            except Exception:
                continue
            if df0 is None or df0.empty:
                continue
            df0.columns = [str(c).strip() for c in df0.columns]
            cands = list_numeric_candidates(df0)
            if not cands:
                continue
            chosen_col_name = prompt_user_choose_column(cands)
            if chosen_col_name is None:
                raise ValueError("已取消手动选择。")
            log(f"[INFO] 你选择的目标列：{chosen_col_name}")
            break
        if chosen_col_name is None:
            raise ValueError("manual 模式下未在任何文件中找到可供选择的数值列。")

    for fp in files:
        try:
            df = read_csv_with_sep_hint(fp)
        except Exception as e:
            log(f"[WARN] 读取失败，跳过：{fp} | {e}")
            continue

        if df is None or df.empty:
            log(f"[WARN] 空文件或解析结果为空，跳过：{fp}")
            continue

        # 清理列名空白
        df.columns = [str(c).strip() for c in df.columns]

        # 确定目标列
        if cfg.TARGET_COLUMN.lower() == "manual":
            col_name = chosen_col_name
            if col_name not in df.columns:
                log(f"[WARN] 文件缺少手动选择的列 '{col_name}'，跳过：{fp}")
                continue
        else:
            lookup = {c.lower(): c for c in df.columns}
            key = cfg.TARGET_COLUMN.lower()
            if key not in lookup:
                log(f"[WARN] 文件 {fp} 不含目标列 '{cfg.TARGET_COLUMN}'，实际列：{list(df.columns)}，跳过。")
                continue
            col_name = lookup[key]
            chosen_col_name = col_name  # 记录用于提示

        # 取数值并清理
        col = pd.to_numeric(df[col_name], errors="coerce")
        if cfg.DROPNA:
            col = col.replace([np.inf, -np.inf], np.nan).dropna()

        if col.shape[0] == 0:
            log(f"[WARN] 列 '{col_name}' 在文件 {fp} 为空或全 NaN，跳过。")
            continue

        series_list.append(col.values.astype(np.float32))

    if len(series_list) == 0:
        raise ValueError(
            "No objects to concatenate：找到了 CSV，但没有任何文件提供可用数据。\n"
            f"- manual：检查你选的列在其他文件中是否存在。\n"
            f"- 指定列：请确认列名无误（当前：{cfg.TARGET_COLUMN}）。"
        )

    # 串接为一条长序列
    full_series = np.concatenate(series_list, axis=0)
    if cfg.VERBOSE:
        log(f"[INFO] 串接后长度：{full_series.shape[0]}，目标列：{chosen_col_name or cfg.TARGET_COLUMN}")

    # 滑窗
    wins = sliding_windows(full_series, cfg.WINDOW_SIZE, cfg.STEP)
    if wins.shape[0] == 0:
        raise ValueError(
            f"滑窗后窗口数为 0。请调整 window/step 或保证序列足够长。"
            f" 当前 window={cfg.WINDOW_SIZE}, step={cfg.STEP}, 总长={full_series.shape[0]}"
        )

    # 归一化
    wins = normalize_windows(wins, cfg.NORMALIZE)

    log(f"[OK] 预处理完成：窗口数={wins.shape[0]}, 每窗长度={wins.shape[1]}, 归一化={cfg.NORMALIZE}")
    return wins, chosen_col_name

# ---------------- CLI ----------------
def parse_args() -> Config:
    p = argparse.ArgumentParser(description="CSV 读取与预处理（适配 sep=;，支持手动选列）")
    p.add_argument("--data_dir", type=str, default="./data", help="数据目录")
    p.add_argument("--pattern", type=str, default="*.csv", help="文件匹配模式")
    p.add_argument("--no_recursive", action="store_true", help="不递归扫描子目录")
    p.add_argument("--target_column", type=str, default="manual", help="目标列名或 'manual'（交互式选择列）")
    p.add_argument("--dropna", action="store_true", help="丢弃 NaN/Inf（默认 False）")
    p.add_argument("--normalize", type=str, default="zscore", choices=["zscore", "minmax", "none"], help="窗口归一化方式")
    p.add_argument("--window_size", type=int, default=256, help="滑窗长度")
    p.add_argument("--step", type=int, default=128, help="滑窗步长")
    p.add_argument("--save_dir", type=str, default="./npy", help="输出 .npy 保存目录")
    p.add_argument("--quiet", action="store_true", help="减少日志输出")
    args = p.parse_args()

    cfg = Config(
        DATA_DIR=args.data_dir,
        FILE_GLOB=args.pattern,
        RECURSIVE=not args.no_recursive,
        TARGET_COLUMN=args.target_column,
        DROPNA=args.dropna,
        NORMALIZE=args.normalize,
        WINDOW_SIZE=args.window_size,
        STEP=args.step,
        VERBOSE=not args.quiet,
        DATA_SAVE=args.save_dir
    )
    return cfg


def main():
    cfg = parse_args()
    try:
        windows, chosen_col_name = load_and_preprocess_data(cfg)
    except Exception as e:
        log("\n[ERROR] 数据预处理失败：")
        log(str(e))
        sys.exit(1)

    # --- (1. 新增：计算后半部分的起始索引) ---
    n_total_windows = len(windows)
    # 整数除法，例如 101 // 2 = 50。我们将保留 [50:]，即 51 个窗口
    start_idx = n_total_windows // 2

    if start_idx == 0 and n_total_windows > 0:
        log(f"[INFO] 窗口总数 ({n_total_windows}) 太少，无法取半，将保留所有窗口。")
        windows_to_save = windows
        file_suffix = ""  # 文件名不加后缀
    elif n_total_windows == 0:
        log("[WARN] 没有生成任何窗口，无法保存。")
        sys.exit(1)
    else:
        # --- (2. 修改：只保留后半部分) ---
        windows_to_save = windows[start_idx:]
        log(f"[INFO] 已截取: 原有 {n_total_windows} 个窗口, 只保留后半部分 {len(windows_to_save)} 个 (从索引 {start_idx} 开始)")
        file_suffix = "_LatterHalf"  # 文件名后缀
    # --- 修改结束 ---

    # --- 保存 ---
    save_dir = os.path.abspath(cfg.DATA_SAVE)
    os.makedirs(save_dir, exist_ok=True)

    data_name = os.path.basename(os.path.abspath(cfg.DATA_DIR)) or "data"
    col_name_for_file = sanitize_filename(chosen_col_name or cfg.TARGET_COLUMN)

    # --- (3. 修改：文件名中添加后缀) ---
    file_name = f"{sanitize_filename(data_name)}__{col_name_for_file}{file_suffix}.npy"
    out_npy = os.path.join(save_dir, file_name)

    # --- (4. 修改：保存截取后的数组) ---
    np.save(out_npy, windows_to_save)
    log(f"[SAVE] 已保存到：{out_npy}")
    log("[DONE]")


if __name__ == "__main__":
    main()
