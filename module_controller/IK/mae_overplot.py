# # -*- coding: utf-8 -*-
# import os
# import re
# import csv
# from typing import Dict, List, Optional

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt


# # =========================================================
# # USER SETTINGS
# # =========================================================
# CSV_PATHS = [
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_1\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_2\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_3\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_4\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
# ]

# LABELS = [
#     "#Modules=1",
#     "#Modules=2",
#     "#Modules=3",
#     "#Modules=4",
#     "#Modules=5",
# ]

# OUT_PNG = r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\voltage_mae_band_rev.png"

# # x軸
# STEP_INTERVAL_SEC = 5.0
# X_AXIS = "time"   # "time" 固定運用でOK（必要なら "step" も可）

# # y軸（今回は MAE）
# Y_MEAN_COL = "mae_all_lcr_mean"
# Y_STD_COL  = "mae_all_lcr_std"
# Y_LABEL = "MAE [V]"

# # フォント
# plt.rcParams["font.family"] = "Times New Roman"

# # 5) 表示設定
# SHIFT_ORIGIN_TO_FIRST = True     # ★ 先頭点を 0 にする
# SHOW_BAND = True                # std帯を描く
# SHOW_BAND_LEGEND = True        # 帯は凡例に出さない（線だけで十分なことが多い）
# BAND_ALPHA = 0.15               # std帯の透明度
# YLIM_BOTTOM_ZERO = True         # y下限0固定


# # =========================================================
# # 実装
# # =========================================================

# def _read_voltage_summary_csv(path: str) -> Dict[str, np.ndarray]:
#     """
#     Reads voltage_error_summary_by_fbstep.csv

#     required columns:
#       fb_step, mae_all_lcr_mean, mae_all_lcr_std
#     """
#     df = pd.read_csv(path)

#     need = ["fb_step", Y_MEAN_COL, Y_STD_COL]
#     for k in need:
#         if k not in df.columns:
#             raise KeyError(f"Missing column '{k}' in: {path}")

#     # fb_step_00 -> 0, fb_step_01 -> 1, ...
#     step_num = df["fb_step"].astype(str).str.extract(r"(\d+)$").astype(int)[0].to_numpy(np.int32)

#     # time axis
#     time_sec = step_num.astype(np.float32) * float(STEP_INTERVAL_SEC)

#     mean = df[Y_MEAN_COL].astype(np.float32).to_numpy()
#     std  = df[Y_STD_COL].astype(np.float32).to_numpy()

#     # sort by step_num (念のため)
#     order = np.argsort(step_num)
#     step_num = step_num[order]
#     time_sec = time_sec[order]
#     mean = mean[order]
#     std = std[order]

#     return {"step": step_num, "time_sec": time_sec, "mean": mean, "std": std}


# def _auto_label_from_path(csv_path: str) -> str:
#     # ...\maxmod_5\...\voltage_error_summary_by_fbstep.csv -> maxmod_5
#     s = csv_path.replace("/", "\\")
#     m = re.search(r"(maxmod_\d+)", s)
#     if m:
#         return m.group(1)
#     return os.path.basename(os.path.dirname(csv_path.rstrip("/\\")))


# def load_series(csv_path: str, label: Optional[str], x_axis: str) -> Dict[str, np.ndarray]:
#     d = _read_voltage_summary_csv(csv_path)

#     if x_axis == "time":
#         x = d["time_sec"].astype(np.float32)
#     elif x_axis == "step":
#         x = d["step"].astype(np.float32)
#     else:
#         raise ValueError("X_AXIS must be 'time' or 'step'")

#     if SHIFT_ORIGIN_TO_FIRST:
#         x = x - float(x[0])  # ★ 先頭を0に

#     if label is None or str(label).strip() == "":
#         label = _auto_label_from_path(csv_path)

#     return {"x": x, "mean": d["mean"], "std": d["std"], "label": label}


# def overlay_plot(series_list: List[Dict[str, np.ndarray]]) -> None:
#     plt.figure(figsize=(7, 4.5))

#     for s in series_list:
#         # mean line
#         (line,) = plt.plot(s["x"], s["mean"], marker="o", label=s["label"])

#         # std band
#         if SHOW_BAND:
#             plt.fill_between(
#                 s["x"],
#                 s["mean"] - s["std"],
#                 s["mean"] + s["std"],
#                 alpha=BAND_ALPHA,
#                 color=line.get_color(),
#                 label=(f'{s["label"]} (std)' if SHOW_BAND_LEGEND else None),
#             )

#     # axis labels / ticks
#     xlabel = "Time [s]" if X_AXIS == "time" else "Time step"
#     plt.xlabel(xlabel, fontsize=18)
#     plt.ylabel(Y_LABEL, fontsize=18)
#     plt.xticks(fontsize=16)
#     plt.yticks(fontsize=16)

#     plt.grid(True, linestyle="--", alpha=0.5)

#     if YLIM_BOTTOM_ZERO:
#         plt.ylim(bottom=0.0)

#     # auto xlim
#     xmin = min(float(s["x"][0]) for s in series_list)
#     xmax = max(float(s["x"][-1]) for s in series_list)
#     plt.xlim(xmin, xmax)

#     plt.legend(fontsize=14, loc="upper right")
#     plt.tight_layout()
#     plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
#     plt.close()
#     print(f"[OK] saved -> {OUT_PNG}")


# def main():
#     if LABELS is not None and len(LABELS) != len(CSV_PATHS):
#         raise ValueError("LABELS length must match CSV_PATHS length (or set LABELS=None).")

#     series_list = []
#     for i, p in enumerate(CSV_PATHS):
#         lab = None if LABELS is None else LABELS[i]
#         series_list.append(load_series(p, lab, X_AXIS))

#     overlay_plot(series_list)


# if __name__ == "__main__":
#     main()



# -*- coding: utf-8 -*-
import os
import re
import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# USER SETTINGS
# =========================================================
CSV_PATHS = [
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_1\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_2\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_3\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_4\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5\voltage_error_summary_by_step.csv",
]

LABELS = [
    "#Modules=1",
    "#Modules=2",
    "#Modules=3",
    "#Modules=4",
    "#Modules=5",
]

OUT_PNG = r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\voltage_mae_band_rev.png"

STEP_INTERVAL_SEC = 5.0
X_AXIS = "time"

Y_MEAN_COL = "mae_all_lcr_mean"
Y_STD_COL  = "mae_all_lcr_std"
Y_LABEL = "MAE [V]"

plt.rcParams["font.family"] = "Times New Roman"

SHIFT_ORIGIN_TO_FIRST = True
SHOW_BAND = True
BAND_ALPHA = 0.15
YLIM_BOTTOM_ZERO = True


# =========================================================
# CSV LOAD
# =========================================================

def _read_voltage_summary_csv(path: str) -> Dict[str, np.ndarray]:
    df = pd.read_csv(path)

    need = ["fb_step", Y_MEAN_COL, Y_STD_COL]
    for k in need:
        if k not in df.columns:
            raise KeyError(f"Missing column '{k}' in: {path}")

    step_num = df["fb_step"].astype(str).str.extract(r"(\d+)$").astype(int)[0].to_numpy(np.int32)
    time_sec = step_num.astype(np.float32) * float(STEP_INTERVAL_SEC)

    mean = df[Y_MEAN_COL].astype(np.float32).to_numpy()
    std  = df[Y_STD_COL].astype(np.float32).to_numpy()

    order = np.argsort(step_num)
    return {
        "step": step_num[order],
        "time_sec": time_sec[order],
        "mean": mean[order],
        "std": std[order],
    }


def load_series(csv_path: str, label: Optional[str], x_axis: str) -> Dict[str, np.ndarray]:
    d = _read_voltage_summary_csv(csv_path)

    x = d["time_sec"] if x_axis == "time" else d["step"].astype(np.float32)

    if SHIFT_ORIGIN_TO_FIRST:
        x = x - float(x[0])

    return {"x": x, "mean": d["mean"], "std": d["std"], "label": label}


# =========================================================
# PLOT
# =========================================================

def overlay_plot(series_list: List[Dict[str, np.ndarray]]) -> None:
    plt.figure(figsize=(7, 4.8))

    legend_handles = []
    legend_labels  = []

    for s in series_list:
        (line,) = plt.plot(s["x"], s["mean"], marker="o")
        legend_handles.append(line)
        legend_labels.append(f'{s["label"]} (mean)')

        if SHOW_BAND:
            band = plt.fill_between(
                s["x"],
                s["mean"] - s["std"],
                s["mean"] + s["std"],
                alpha=BAND_ALPHA,
                color=line.get_color(),
            )
            legend_handles.append(band)
            legend_labels.append(f'{s["label"]} (std)')

    xlabel = "Time [s]" if X_AXIS == "time" else "Time step"
    plt.xlabel(xlabel, fontsize=18)
    plt.ylabel(Y_LABEL, fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.grid(True, linestyle="--", alpha=0.5)

    if YLIM_BOTTOM_ZERO:
        plt.ylim(bottom=0.0)

    xmin = min(float(s["x"][0]) for s in series_list)
    xmax = max(float(s["x"][-1]) for s in series_list)
    plt.xlim(xmin, xmax)

    # ===== legend outside with auto line break =====
    n_items = len(legend_labels)
    if n_items <= 6:
        ncol = 1
    elif n_items <= 10:
        ncol = 2
    else:
        ncol = 3

    # ===== legend inside (upper-right) with auto line break =====
    n_items = len(legend_labels)

    # 自動改行（横に並べる数）
    if n_items <= 6:
        ncol = 1
    elif n_items <= 10:
        ncol = 2
    else:
        ncol = 3

    plt.legend(
        legend_handles,
        legend_labels,
        fontsize=14,
        loc="upper right",   # ← グラフ内右上
        ncol=ncol,           # ← 自動改行
        frameon=True,
        facecolor="white",   # ← 背景白で可読性UP
        framealpha=0.9       # ← ほんの少し透過
    )

    plt.tight_layout()

    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] saved -> {OUT_PNG}")


# =========================================================
# MAIN
# =========================================================

def main():
    if LABELS is not None and len(LABELS) != len(CSV_PATHS):
        raise ValueError("LABELS length must match CSV_PATHS length")

    series_list = []
    for i, p in enumerate(CSV_PATHS):
        series_list.append(load_series(p, LABELS[i], X_AXIS))

    overlay_plot(series_list)


if __name__ == "__main__":
    main()
