"""
viz_weights.py — DTP v3 权重可视化工具
======================================

功能：
  1. 三组实验对比曲线（test acc / dW_raw / ||W||_avg）
  2. Per-layer 权重范数热力图（epoch × layer）
  3. Per-layer 最大奇异值热力图（epoch × layer，反映矩阵"方向拉伸"）
  4. Q/K/V vs fc2 范数分离曲线（若存在 fc2 层）
  5. 权重变化速率（Δ||W||_F per epoch，反映学习节奏）

用法：
  python viz_weights.py                         # 自动读取 result/ 下所有已有文件
  python viz_weights.py --out_dir result/figs   # 指定输出目录

依赖：
  pip install pandas matplotlib seaborn
"""

import argparse
import os
import re
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ── 配色方案（每个实验一个颜色）───────────────────────────────────────────────
PALETTE = {
    "dtp_attn":          "#2196F3",   # 蓝
    "dtp_fc2 (old lr)":  "#F44336",   # 红
    "dtp_fc2 (conservative)": "#4CAF50",   # 绿
}

# ── 1. 读取 metrics CSV ────────────────────────────────────────────────────────

def load_metrics(csv_path: str) -> pd.DataFrame | None:
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    return df


# ── 2. 读取 layer_stats CSV ───────────────────────────────────────────────────

def load_layer_stats(csv_path: str) -> pd.DataFrame | None:
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    return df


# ── 3. 三组实验对比曲线 ────────────────────────────────────────────────────────

def plot_comparison(exps: dict, out_dir: str):
    """
    exps: { label: pd.DataFrame(columns=[epoch,train_acc,test_acc,dw_raw_avg,w_norm_avg]) }
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("DTP v3 Experiment Comparison", fontsize=14, fontweight="bold")

    metrics = [
        ("test_acc",    "Test Accuracy (%)",      "Test Acc"),
        ("dw_raw_avg",  "dW_raw (Frobenius, avg)", "dW_raw"),
        ("w_norm_avg",  "||W||_F avg",             "W Norm"),
    ]

    for ax, (col, ylabel, title) in zip(axes, metrics):
        for label, df in exps.items():
            if df is None or col not in df.columns:
                continue
            color = PALETTE.get(label, None)
            ax.plot(df["epoch"], df[col], label=label, color=color, linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, "comparison_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [viz] 保存: {path}")


# ── 4. Per-layer 权重范数热力图 ────────────────────────────────────────────────

def _extract_heatmap(df: pd.DataFrame, metric: str, layer_type: str = "qkv") -> np.ndarray | None:
    """
    从 layer_stats df 中提取 (epoch × 12层) 的矩阵。
    metric: 'norm' | 'std' | 'svmax'
    layer_type: 'q' | 'k' | 'v' | 'fc2'
    """
    epochs = sorted(df["epoch"].unique())
    n_layers = 12

    mat = np.zeros((len(epochs), n_layers))
    for ei, ep in enumerate(epochs):
        row = df[df["epoch"] == ep].iloc[0]
        for li in range(n_layers):
            col = f"L{li:02d}_{layer_type}_{metric}"
            mat[ei, li] = row.get(col, np.nan)

    if np.isnan(mat).all():
        return None
    return mat


def plot_layer_heatmaps(df: pd.DataFrame, label: str, out_dir: str):
    """
    画三张热力图：Q 范数 / V 范数 / fc2 范数（如有）
    每张图：行=epoch，列=layer index
    """
    configs = [
        ("q",   "norm",  "Q Weight Norm (||W||_F)"),
        ("v",   "norm",  "V Weight Norm (||W||_F)"),
        ("q",   "svmax", "Q Max Singular Value (sigma_max)"),
        ("fc2", "norm",  "fc2 Weight Norm (||W||_F)"),
        ("fc2", "svmax", "fc2 Max Singular Value (sigma_max)"),
    ]

    for layer_type, metric, title in configs:
        mat = _extract_heatmap(df, metric, layer_type)
        if mat is None:
            continue

        epochs = sorted(df["epoch"].unique())
        fig, ax = plt.subplots(figsize=(13, max(4, len(epochs) * 0.18 + 1)))
        im = ax.imshow(mat, aspect="auto", cmap="viridis", origin="upper")
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_xlabel("Layer index (0 → 11)")
        ax.set_ylabel("Epoch")
        ax.set_title(f"{label} | {title}", fontsize=11)
        ax.set_xticks(range(12))
        # y 轴显示每 5 个 epoch 的刻度
        ytick_step = max(1, len(epochs) // 10)
        ax.set_yticks(range(0, len(epochs), ytick_step))
        ax.set_yticklabels(epochs[::ytick_step])

        safe_label = re.sub(r"[^\w]", "_", label)
        path = os.path.join(out_dir, f"heatmap_{safe_label}_{layer_type}_{metric}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  [viz] 保存: {path}")


# ── 5. Q/K/V vs fc2 范数分离曲线（12层平均）────────────────────────────────────

def plot_qkv_vs_fc2(df: pd.DataFrame, label: str, out_dir: str):
    """
    比较 Q/K/V 层平均范数 vs fc2 层平均范数，观察两组权重的学习节奏差异。
    """
    epochs = sorted(df["epoch"].unique())
    has_fc2 = any(f"L00_fc2_norm" in df.columns for _ in [1])

    q_norms, k_norms, v_norms = [], [], []
    fc2_norms = [] if has_fc2 else None
    for ep in epochs:
        row = df[df["epoch"] == ep].iloc[0]
        q_vals  = [row.get(f"L{i:02d}_q_norm", np.nan)   for i in range(12)]
        k_vals  = [row.get(f"L{i:02d}_k_norm", np.nan)   for i in range(12)]
        v_vals  = [row.get(f"L{i:02d}_v_norm", np.nan)   for i in range(12)]
        q_norms.append(np.nanmean(q_vals))
        k_norms.append(np.nanmean(k_vals))
        v_norms.append(np.nanmean(v_vals))
        if has_fc2:
            fc2_vals = [row.get(f"L{i:02d}_fc2_norm", np.nan) for i in range(12)]
            fc2_norms.append(np.nanmean(fc2_vals))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{label} | Q/K/V vs fc2 Weight Norm Evolution", fontsize=12)

    # Left: absolute norms
    ax = axes[0]
    ax.plot(epochs, q_norms,   label="Q (avg 12 layers)", color="#2196F3")
    ax.plot(epochs, k_norms,   label="K (avg 12 layers)", color="#03A9F4", linestyle="--")
    ax.plot(epochs, v_norms,   label="V (avg 12 layers)", color="#00BCD4", linestyle=":")
    if has_fc2 and not np.isnan(fc2_norms).all():
        ax.plot(epochs, fc2_norms, label="fc2 (avg 12 layers)", color="#FF5722", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("||W||_F (avg over layers)")
    ax.set_title("Absolute Weight Norm")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: rate of change
    ax = axes[1]
    def delta(arr):
        arr = np.array(arr)
        return np.concatenate([[0], np.diff(arr)])

    ax.plot(epochs, delta(q_norms),   label="Delta Q norm",   color="#2196F3")
    ax.plot(epochs, delta(k_norms),   label="Delta K norm",   color="#03A9F4", linestyle="--")
    ax.plot(epochs, delta(v_norms),   label="Delta V norm",   color="#00BCD4", linestyle=":")
    if has_fc2 and not np.isnan(fc2_norms).all():
        ax.plot(epochs, delta(fc2_norms), label="Delta fc2 norm", color="#FF5722", linewidth=2)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Delta ||W||_F per epoch")
    ax.set_title("Weight Change Rate (+: growing, -: shrinking)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    safe_label = re.sub(r"[^\w]", "_", label)
    path = os.path.join(out_dir, f"qkv_vs_fc2_{safe_label}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [viz] 保存: {path}")


# ── 6. 权重统计：histogram + block heatmap ────────────────────────────────────

def plot_weight_stats_summary(df: pd.DataFrame, label: str, out_dir: str):
    """
    For each of Q / V (and fc2 if present), produce a combined figure with:
      Left  : block heatmap (epoch × layer) of weight norm
      Right : histogram of all norm values across layers & epochs
    """
    os.makedirs(out_dir, exist_ok=True)
    epochs = sorted(df["epoch"].unique())

    for layer_type in ["q", "v", "fc2"]:
        mat = _extract_heatmap(df, "norm", layer_type)
        if mat is None:
            continue

        fig, (ax_heat, ax_hist) = plt.subplots(1, 2, figsize=(14, max(4, len(epochs) * 0.15 + 2)))
        fig.suptitle(f"{label} | {layer_type.upper()} Weight Norm", fontsize=12, fontweight="bold")

        # ── Left: block heatmap (epoch × layer) ──────────────────────────
        im = ax_heat.imshow(mat, aspect="auto", cmap="viridis", origin="upper",
                            interpolation="nearest")
        plt.colorbar(im, ax=ax_heat, shrink=0.8, label="||W||_F")
        ax_heat.set_xlabel("Layer index")
        ax_heat.set_ylabel("Epoch")
        ax_heat.set_title("Block Heatmap (epoch × layer)")
        ax_heat.set_xticks(range(mat.shape[1]))
        ytick_step = max(1, len(epochs) // 10)
        ax_heat.set_yticks(range(0, len(epochs), ytick_step))
        ax_heat.set_yticklabels(epochs[::ytick_step])

        # ── Right: histogram of all norm values ───────────────────────────
        vals = mat[~np.isnan(mat)].flatten()
        ax_hist.hist(vals, bins=40, color="#5C85D6", alpha=0.85, edgecolor="white",
                     linewidth=0.4, density=False)
        mean_v, std_v = vals.mean(), vals.std()
        ax_hist.axvline(mean_v,          color="red",    linestyle="--", linewidth=1.5,
                        label=f"mean={mean_v:.3f}")
        ax_hist.axvline(mean_v + std_v,  color="orange", linestyle=":",  linewidth=1.2,
                        label=f"±std={std_v:.3f}")
        ax_hist.axvline(mean_v - std_v,  color="orange", linestyle=":",  linewidth=1.2)
        ax_hist.set_xlabel("||W||_F value")
        ax_hist.set_ylabel("Count")
        ax_hist.set_title("Distribution (all layers & epochs)")
        ax_hist.legend(fontsize=9)
        ax_hist.grid(True, alpha=0.3)

        plt.tight_layout()
        safe_label = re.sub(r"[^\w]", "_", label)
        path = os.path.join(out_dir, f"weight_stats_{safe_label}_{layer_type}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  [viz] 保存: {path}")


# ── 7. 各层范数随 epoch 的走势（折线图，12 条线）────────────────────────────────

def plot_per_layer_lines(df: pd.DataFrame, label: str, layer_type: str,
                         metric: str, out_dir: str):
    """
    每一层画一条线，观察各层的个体差异（是否某些层特别不稳定）。
    """
    epochs = sorted(df["epoch"].unique())
    fig, ax = plt.subplots(figsize=(12, 5))

    cmap = plt.cm.get_cmap("tab20", 12)
    any_data = False
    for li in range(12):
        col = f"L{li:02d}_{layer_type}_{metric}"
        if col not in df.columns:
            continue
        vals = [df[df["epoch"] == ep].iloc[0][col] for ep in epochs]
        ax.plot(epochs, vals, label=f"Layer {li}", color=cmap(li), linewidth=1.2)
        any_data = True

    if not any_data:
        plt.close(fig)
        return

    ax.set_xlabel("Epoch")
    ylabel_map = {"norm": "||W||_F", "std": "W std", "svmax": "sigma_max(W)"}
    ax.set_ylabel(ylabel_map.get(metric, metric))
    ax.set_title(f"{label} | {layer_type.upper()} per-layer {metric}")
    ax.legend(fontsize=7, ncol=4, loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    safe_label = re.sub(r"[^\w]", "_", label)
    path = os.path.join(out_dir, f"per_layer_{safe_label}_{layer_type}_{metric}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [viz] 保存: {path}")


# ── 7. 权重快照图（weight matrix / distribution / singular values）────────────

def plot_weight_snapshot(model, epoch: int, out_dir: str,
                         snapshot_layers: list = None):
    """
    Per-epoch weight snapshot. Each row = one component; 3 columns:
      Left  : 2D weight heatmap (RdBu_r, subsampled to ≤128×128)
      Middle: weight value histogram + mean/std lines
      Right : singular value spectrum (log scale)

    Components: FC_head, pinv_layer{i}_query/key/value, vit_layer{i}_query/key/value
    for i in snapshot_layers (default: [0, layers//2, layers-1]).
    """
    os.makedirs(out_dir, exist_ok=True)
    num_layers = len(model.vit.encoder.layer)

    if snapshot_layers is None:
        snapshot_layers = sorted({0, num_layers // 2, num_layers - 1})

    components = []
    if hasattr(model, "head"):
        components.append(("FC_head", model.head.weight.data.float().cpu()))

    if all(hasattr(model, attr) for attr in ["dtp_q", "dtp_k", "dtp_v"]):
        for li in snapshot_layers:
            for tag, mlist in [("query", model.dtp_q),
                                ("key",   model.dtp_k),
                                ("value", model.dtp_v)]:
                if li < len(mlist):
                    components.append((f"pinv_layer{li}_{tag}",
                                       mlist[li].weight.data.float().cpu()))

    for li in snapshot_layers:
        enc = model.vit.encoder.layer[li].attention.attention
        for tag, proj in [("query", enc.query),
                           ("key",   enc.key),
                           ("value", enc.value)]:
            components.append((f"vit_layer{li}_{tag}",
                               proj.weight.data.float().cpu()))

    n_rows = len(components)
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 3.5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(f"Weight Visualization @ Epoch {epoch}",
                 fontsize=14, fontweight="bold")

    for row, (name, W) in enumerate(components):
        W_np = W.numpy()

        # ── Col 0: 2D heatmap ────────────────────────────────────────────
        ax = axes[row, 0]
        H, C_ = W_np.shape
        sr = max(1, H // 128);  sc = max(1, C_ // 128)
        W_sub = W_np[::sr, ::sc]
        vmax  = max(abs(W_sub.min()), abs(W_sub.max()), 1e-6)
        im = ax.imshow(W_sub, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"{name} (heatmap)", fontsize=8)
        ax.set_xlabel("Input dim",  fontsize=7)
        ax.set_ylabel("Output dim", fontsize=7)
        ax.tick_params(labelsize=6)

        # ── Col 1: distribution histogram ────────────────────────────────
        ax = axes[row, 1]
        vals = W_np.flatten()
        ax.hist(vals, bins=80, color="#5C85D6", alpha=0.8, density=True)
        mean_v, std_v = vals.mean(), vals.std()
        ax.axvline(mean_v,           color="red",    linestyle="--", linewidth=1.2,
                   label=f"mean={mean_v:.4f}")
        ax.axvline(mean_v + std_v,   color="orange", linestyle=":",  linewidth=1.0,
                   label=f"std={std_v:.4f}")
        ax.axvline(mean_v - std_v,   color="orange", linestyle=":",  linewidth=1.0)
        ax.set_title(f"{name} (distribution)", fontsize=8)
        ax.set_xlabel("Weight value", fontsize=7)
        ax.set_ylabel("Density",      fontsize=7)
        ax.legend(fontsize=6)
        ax.tick_params(labelsize=6)

        # ── Col 2: singular value spectrum ───────────────────────────────
        ax = axes[row, 2]
        try:
            svs = torch.linalg.svdvals(torch.from_numpy(W_np)).numpy()
            ax.semilogy(svs, color="#2196F3", linewidth=1.5)
        except Exception:
            ax.text(0.5, 0.5, "SVD failed", ha="center", transform=ax.transAxes)
        ax.set_title(f"{name} (singular values)", fontsize=8)
        ax.set_xlabel("Index",                   fontsize=7)
        ax.set_ylabel("Singular value (log scale)", fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=6)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(out_dir, f"weight_snapshot_ep{epoch:04d}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [viz] Weight snapshot saved: {path}")


# ── 8. 主入口 ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Weight visualization — auto-discovers runs/")
    parser.add_argument("--runs_dir", type=str, default="runs",
                        help="Root directory containing run subfolders (default: runs/)")
    parser.add_argument("--out_dir",  type=str, default=None,
                        help="Output directory for figures (default: runs/figs/)")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.runs_dir, "figs")
    os.makedirs(out_dir, exist_ok=True)

    # ── Auto-discover all metrics_*.csv under runs_dir ──────────────────────
    exps_metrics = {}
    exps_layer   = {}
    for entry in sorted(os.scandir(args.runs_dir), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        label = entry.name
        # find any metrics CSV in the subfolder
        for fname in os.listdir(entry.path):
            if fname.startswith("metrics") and fname.endswith(".csv"):
                df = load_metrics(os.path.join(entry.path, fname))
                if df is not None:
                    exps_metrics[label] = df
                break
        # find layer_stats CSV if present
        ls_path = os.path.join(entry.path, "layer_stats.csv")
        df_ls = load_layer_stats(ls_path)
        if df_ls is not None:
            exps_layer[label] = df_ls

    if not exps_metrics:
        print(f"No metrics CSVs found under '{args.runs_dir}'. Exiting.")
        return

    print(f"Found {len(exps_metrics)} run(s): {list(exps_metrics.keys())}")

    # ── Plot 1: comparison curves ────────────────────────────────────────────
    print("\n[1] Plotting comparison curves ...")
    plot_comparison(exps_metrics, out_dir)

    if not exps_layer:
        print("No layer_stats.csv found — skipping per-layer plots.")
    else:
        # ── Plot 2: weight stats (histogram + block heatmap) ────────────────
        print("\n[2] Plotting weight stats (histogram + block heatmap) ...")
        for label, df in exps_layer.items():
            plot_weight_stats_summary(df, label, out_dir)

        # ── Plot 3: per-layer heatmaps ───────────────────────────────────────
        print("\n[3] Plotting per-layer weight norm heatmaps ...")
        for label, df in exps_layer.items():
            plot_layer_heatmaps(df, label, out_dir)

        # ── Plot 4: Q/K/V vs fc2 norm curves ────────────────────────────────
        print("\n[4] Plotting Q/K/V vs fc2 norm curves ...")
        for label, df in exps_layer.items():
            plot_qkv_vs_fc2(df, label, out_dir)

        # ── Plot 5: per-layer line plots (12 lines) ──────────────────────────
        print("\n[5] Plotting per-layer line plots ...")
        for label, df in exps_layer.items():
            for layer_type in ["q", "v", "fc2"]:
                for metric in ["norm", "svmax"]:
                    plot_per_layer_lines(df, label, layer_type, metric, out_dir)

    print(f"\n✅ Done! Figures saved to: {out_dir}")

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" Summary")
    print("=" * 60)
    for label, df in exps_metrics.items():
        last = df[df["epoch"] == df["epoch"].max()].iloc[0]
        best = df["test_acc"].max()
        extra = ""
        if "dw_raw_avg" in df.columns:
            extra += f"  dW_raw={last['dw_raw_avg']:.3f}"
        if "w_norm_avg" in df.columns:
            extra += f"  W_norm={last['w_norm_avg']:.2f}"
        print(f"  {label:<32}  ep{int(last['epoch'])}_test={last['test_acc']:.2f}%"
              f"  best={best:.2f}%{extra}")


if __name__ == "__main__":
    main()
