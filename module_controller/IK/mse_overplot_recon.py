# -*- coding: utf-8 -*-
"""
overlay_mse_summary_noargs.py

複数実験の mse_summary.csv（per-trial ref @ step=1 正規化）を読み込み、
mean ± std を同一グラフにオーバープロットする（argparseなし）。

前提CSV列:
  step, time_sec, mse_norm_mean, mse_norm_std
"""

import os
import csv
from typing import List, Dict, Optional

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"


# =========================================================
# ★ ここだけ編集すればOK
# =========================================================

# legend settings
LEGEND_PAD_AX = 0.01          # 軸内の余白（axes fraction）
LEGEND_FONTSIZE = 14          # legendの基本フォントサイズ（軸ラベル等は変えない）
LEGEND_MIN_FONTSIZE = 10      # どうしても収まらない時の下限（「確実に収める」ための保険）

# 1) 重ねたい mse_summary.csv のパス（順番がそのまま凡例の順）
CSV_PATHS = [
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_0307\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\mse_summary.csv",
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_recon_2mask_0307\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\mse_summary.csv",
    # r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_recon_false\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\mse_summary.csv",
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_recon_2mask_0307_false\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\mse_summary.csv",
]

# 2) 凡例ラベル（Noneにするとフォルダ名などから自動生成）
LABELS = [
    "normal",
    "reconstructed",
    "occuluded",
]

# 3) x軸： "time" or "step"
X_AXIS = "time"   # "step" にすると step 軸

# 4) 出力PNG
OUT_PNG = r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_recon_2mask_0307\overlay_mse_K0.5_recon.png"

# 5) 表示設定
SHIFT_ORIGIN_TO_FIRST = True     # ★ step=1/time=first を 0 にする
SHOW_BAND = True                # std帯を描く
SHOW_BAND_LEGEND = True         # std帯も凡例に出す（線+帯で2つ出る）
BAND_ALPHA = 0.15               # std帯の透明度
YLIM_BOTTOM_ZERO = True         # y下限0固定


# =========================================================
# 実装
# =========================================================

def _read_mse_summary_csv(path: str) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = list(r)

    if not rows:
        raise ValueError(f"Empty CSV: {path}")

    need = ["step", "time_sec", "mse_norm_mean", "mse_norm_std"]
    for k in need:
        if k not in rows[0]:
            raise KeyError(f"Missing column '{k}' in: {path}")

    step = np.array([int(float(row["step"])) for row in rows], dtype=np.int32)
    time_sec = np.array([float(row["time_sec"]) for row in rows], dtype=np.float32)
    mean = np.array([float(row["mse_norm_mean"]) for row in rows], dtype=np.float32)
    std  = np.array([float(row["mse_norm_std"]) for row in rows], dtype=np.float32)

    return {"step": step, "time_sec": time_sec, "mean": mean, "std": std}


def _auto_label_from_path(csv_path: str) -> str:
    return os.path.basename(os.path.dirname(csv_path.rstrip("/\\")))


def load_series(csv_path: str, label: Optional[str], x_axis: str) -> Dict[str, np.ndarray]:
    d = _read_mse_summary_csv(csv_path)

    if x_axis == "time":
        x = d["time_sec"].astype(np.float32)
    elif x_axis == "step":
        x = d["step"].astype(np.float32)
    else:
        raise ValueError("X_AXIS must be 'time' or 'step'")

    if SHIFT_ORIGIN_TO_FIRST:
        x = x - float(x[0])  # ★ step=1/time=first を 0 に

    if label is None or str(label).strip() == "":
        label = _auto_label_from_path(csv_path)

    return {"x": x, "mean": d["mean"], "std": d["std"], "label": label}


# --------------------------
# Legend: guaranteed inside (right-leaning)
# --------------------------

def _legend_fits(fig, ax, leg) -> bool:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    leg_bb = leg.get_window_extent(renderer=renderer)
    ax_bb = ax.get_window_extent(renderer=renderer)
    return (leg_bb.x0 >= ax_bb.x0 and leg_bb.x1 <= ax_bb.x1 and
            leg_bb.y0 >= ax_bb.y0 and leg_bb.y1 <= ax_bb.y1)


def _try_place_legend(fig, ax, handles, labels, anchor: str, ncol: int, fontsize: int, pad_ax: float):
    anchors = {
        "upper right": (1 - pad_ax, 1 - pad_ax),
        "upper left": (pad_ax, 1 - pad_ax),
        "lower left": (pad_ax, pad_ax),
        "lower right": (1 - pad_ax, pad_ax),
    }
    if anchor not in anchors:
        raise ValueError(f"Unsupported anchor: {anchor}")

    bx, by = anchors[anchor]

    leg = ax.legend(
        handles, labels,
        loc=anchor,
        bbox_to_anchor=(bx, by),
        bbox_transform=ax.transAxes,
        ncol=ncol,
        fontsize=fontsize,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        columnspacing=0.9,
        handletextpad=0.4,
        borderpad=0.4,
    )

    ok = _legend_fits(fig, ax, leg)
    return leg, ok


def place_legend_guaranteed_right(
    fig, ax, handles, labels, *,
    ncol: int,
    fontsize: int,
    pad_ax: float = 0.01,
    min_legend_fontsize: int = 10,
):
    """
    右寄せ優先：upper right → lower right → upper left → lower left
    それでも無理なら legend フォントだけ下げて再試行（確実に収める）
    """
    old = ax.get_legend()
    if old is not None:
        old.remove()

    anchors_order = ["upper right", "lower right", "upper left", "lower left"]

    # まず fontsize 固定で試す
    for a in anchors_order:
        leg, ok = _try_place_legend(fig, ax, handles, labels, a, ncol, fontsize, pad_ax)
        if ok:
            return leg
        leg.remove()

    # ダメなら legend フォントだけ下げる（最後の手段）
    fs = fontsize - 1
    while fs >= min_legend_fontsize:
        for a in anchors_order:
            leg, ok = _try_place_legend(fig, ax, handles, labels, a, ncol, fs, pad_ax)
            if ok:
                return leg
            leg.remove()
        fs -= 1

    # どうしても無理（文字列長すぎ）→ 外に出す（保険）
    leg = ax.legend(
        handles, labels,
        fontsize=min_legend_fontsize,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=min(3, ncol),
        frameon=True
    )
    return leg


def overlay_plot(series_list: List[Dict[str, np.ndarray]]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))

    legend_handles = []
    legend_labels = []

    for s in series_list:
        # mean
        (line,) = ax.plot(s["x"], s["mean"], marker="o")
        legend_handles.append(line)
        legend_labels.append(f'{s["label"]} (mean)')

        # std band
        if SHOW_BAND:
            band = ax.fill_between(
                s["x"],
                s["mean"] - s["std"],
                s["mean"] + s["std"],
                alpha=BAND_ALPHA,
                color=line.get_color(),
            )
            if SHOW_BAND_LEGEND:
                legend_handles.append(band)
                legend_labels.append(f'{s["label"]} (std)')

    # ===== 軸ラベルと目盛フォントサイズ調整 =====
    xlabel = "Time [s]" if X_AXIS == "time" else "Time step"
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel("Normalized MSE", fontsize=18)
    ax.tick_params(axis="both", labelsize=16)

    ax.grid(True, linestyle="--", alpha=0.5)

    if YLIM_BOTTOM_ZERO:
        ax.set_ylim(bottom=0.0)

    # 自動 xlim
    xmin = min(float(s["x"][0]) for s in series_list)
    xmax = max(float(s["x"][-1]) for s in series_list)
    ax.set_xlim(xmin, xmax)

    # ===== legend columns =====
    n_items = len(legend_labels)

    # ★ 特例：3系列×(mean,std)=6項目 → 2行3列
    if n_items == 6:
        ncol = 3
    elif n_items <= 6:
        ncol = 1
    elif n_items <= 10:
        ncol = 2
    else:
        ncol = 3

    # ★ 右寄せ優先で「必ず」収める（無理ならlegendだけ段階的に縮む）
    place_legend_guaranteed_right(
        fig, ax,
        legend_handles, legend_labels,
        ncol=ncol,
        fontsize=LEGEND_FONTSIZE,
        pad_ax=LEGEND_PAD_AX,
        min_legend_fontsize=LEGEND_MIN_FONTSIZE,
    )

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] saved -> {OUT_PNG}")


def main():
    if LABELS is not None and len(LABELS) != len(CSV_PATHS):
        raise ValueError("LABELS length must match CSV_PATHS length (or set LABELS=None).")

    series_list = []
    for i, p in enumerate(CSV_PATHS):
        lab = None if LABELS is None else LABELS[i]
        series_list.append(load_series(p, lab, X_AXIS))

    overlay_plot(series_list)


if __name__ == "__main__":
    main()
