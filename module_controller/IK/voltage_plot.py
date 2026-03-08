### モジュール別プロット

# # -*- coding: utf-8 -*-
# """
# plot_voltage_timeseries_all.py

# 指定された 6 つの root フォルダ配下について:
#   root/
#     trial_00_* ... trial_04_*
#       fb_step_01 ... fb_step_10
#         ik_pred_voltages_clipped.txt  (5行3列: [L,C,R] × 5modules)

# を読み取り、
#   - 横軸: step = 0..10（step0 は 0.0 を仮定）
#   - 縦軸: 電圧 [V]
#   - 1枚の図 = 1モジュールの L/C/R の時系列（予測）
#   - signals.csv の対応行(i+1行目)の真値 L/C/R を赤い太点線で重ねる
# を行い、各 trial フォルダ内に保存する。

# 出力:
#   trial_xx_i/voltage_time_plots/module01.png ... module05.png
# """

# import os
# import re
# import csv
# from pathlib import Path
# from typing import List, Tuple, Optional

# import numpy as np
# import matplotlib.pyplot as plt


# # =========================================================
# # ここだけ編集すればOK
# # =========================================================

# ROOT_FOLDERS = [
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_weight\maxmod_5_all2.0\WEIGHT0K1.0_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_weight\maxmod_5_all2.0\WEIGHT100K1.0_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_weight\maxmod_5_all2.0\WEIGHT200K1.0_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_weight\maxmod_5_all2.0\WEIGHT300K1.0_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_weight\maxmod_5_all2.0\WEIGHT400K1.0_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5",
#     r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_weight\maxmod_5_all2.0\WEIGHT500K1.0_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5",
# ]

# SIGNALS_CSV = r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\devision_net\devnet_data_new\5module_dataset_max_DAC_weight\signals.csv"

# NUM_MODULES = 5
# NUM_FB_STEPS = 10  # fb_step_01..10
# TXT_NAME = "ik_pred_voltages_clipped.txt"

# # 画像の保存先（trialフォルダ内に作るサブフォルダ名）
# OUT_SUBDIR = "voltage_time_plots"


# # =========================================================
# # ユーティリティ
# # =========================================================

# def parse_trial_index(trial_folder_name: str) -> Optional[int]:
#     """
#     trial_*_i の最後の i を取り出す。
#     例:
#       trial_00_3 -> 3
#       trial_04_12_something -> 12 (末尾に数字があればそれ優先)
#     """
#     # 末尾に _<digits> があるパターンを優先
#     m = re.search(r"_([0-9]+)$", trial_folder_name)
#     if m:
#         return int(m.group(1))

#     # trial_XX_YY の YY を拾う
#     m = re.search(r"^trial_[0-9]+_([0-9]+)", trial_folder_name)
#     if m:
#         return int(m.group(1))

#     return None


# def read_signals_csv_row(csv_path: str, row_index_0based_after_header: int) -> np.ndarray:
#     """
#     signals.csv の (header除外後) row_index を読み、(NUM_MODULES, 3) の [L,C,R] にして返す。
#     columns: L1,C1,R1,L2,C2,R2,...,L5,C5,R5
#     """
#     with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
#         reader = csv.reader(f)
#         header = next(reader)  # ヘッダー
#         rows = list(reader)

#     if row_index_0based_after_header < 0 or row_index_0based_after_header >= len(rows):
#         raise IndexError(
#             f"signals.csv row out of range: index={row_index_0based_after_header}, "
#             f"available=0..{len(rows)-1}"
#         )

#     row = rows[row_index_0based_after_header]
#     vals = np.array([float(x) for x in row], dtype=np.float32)

#     expected_cols = NUM_MODULES * 3
#     if vals.size < expected_cols:
#         raise ValueError(f"signals.csv columns too few: got {vals.size}, expected >= {expected_cols}")

#     vals = vals[:expected_cols].reshape(NUM_MODULES, 3)
#     return vals


# def read_pred_txt_matrix(txt_path: str) -> np.ndarray:
#     """
#     ik_pred_voltages_clipped.txt を読み、(NUM_MODULES, 3) float32 で返す。
#     """
#     arr = np.loadtxt(txt_path, dtype=np.float32)
#     if arr.shape != (NUM_MODULES, 3):
#         raise ValueError(f"Unexpected txt shape at {txt_path}: got {arr.shape}, expected {(NUM_MODULES, 3)}")
#     return arr


# def sorted_fb_step_dirs(trial_dir: Path) -> List[Path]:
#     """
#     fb_step_01..fb_step_10 を番号順で返す（存在するものだけ）
#     """
#     dirs = []
#     for p in trial_dir.iterdir():
#         if p.is_dir() and re.match(r"^fb_step_[0-9]{2}$", p.name):
#             dirs.append(p)

#     def key_fn(path: Path) -> int:
#         m = re.search(r"([0-9]{2})$", path.name)
#         return int(m.group(1)) if m else 10**9

#     dirs.sort(key=key_fn)
#     return dirs


# def plot_one_module(
#     steps: np.ndarray,
#     pred_series: np.ndarray,  # shape (len(steps), 3) for [L,C,R]
#     gt_lcr: Optional[np.ndarray],  # shape (3,)
#     title: str,
#     out_path: Path,
# ):
#     """
#     1モジュール分の L/C/R をプロットして保存。
#     """
#     plt.figure(figsize=(7, 4))
#     plt.plot(steps, pred_series[:, 0], marker="o", label="Pred L")
#     plt.plot(steps, pred_series[:, 1], marker="o", label="Pred C")
#     plt.plot(steps, pred_series[:, 2], marker="o", label="Pred R")

#     if gt_lcr is not None:
#         # 赤い点線（太め）で真値を水平線として表示
#         plt.plot(steps, np.full_like(steps, gt_lcr[0], dtype=np.float32), "r:", linewidth=3, label="GT L")
#         plt.plot(steps, np.full_like(steps, gt_lcr[1], dtype=np.float32), "r:", linewidth=3, label="GT C")
#         plt.plot(steps, np.full_like(steps, gt_lcr[2], dtype=np.float32), "r:", linewidth=3, label="GT R")

#     plt.xlabel("Step (0-10)")
#     plt.ylabel("Voltage [V]")
#     plt.title(title)
#     plt.grid(True, linestyle="--", alpha=0.5)
#     plt.xlim(int(steps.min()), int(steps.max()))
#     plt.ylim(0.0, 5.0)  # clipped前提なら見やすいので固定（不要ならコメントアウト）
#     plt.legend(ncol=3, fontsize=9)
#     plt.tight_layout()

#     out_path.parent.mkdir(parents=True, exist_ok=True)
#     plt.savefig(out_path, dpi=200)
#     plt.close()


# # =========================================================
# # メイン処理
# # =========================================================

# def process_one_trial(trial_dir: Path, signals_csv: str):
#     trial_name = trial_dir.name
#     trial_i = parse_trial_index(trial_name)

#     gt_matrix = None
#     if trial_i is not None:
#         # i+1行目（ヘッダー除外後 0-based で i 行目）を読む
#         try:
#             gt_matrix = read_signals_csv_row(signals_csv, trial_i)
#         except Exception as e:
#             print(f"[WARN] Failed to load GT from signals.csv for {trial_name} (i={trial_i}): {e}")
#             gt_matrix = None
#     else:
#         print(f"[WARN] Could not parse trial index i from folder name: {trial_name}")

#     fb_dirs = sorted_fb_step_dirs(trial_dir)

#     # 期待は10個だが、欠けていても動くようにする
#     if len(fb_dirs) == 0:
#         print(f"[WARN] No fb_step_XX dirs found in {trial_dir}")
#         return

#     # steps: 0..(1+len(fb_dirs)) ただし通常は 0..10
#     steps = np.arange(0, 1 + len(fb_dirs), dtype=np.int32)

#     # pred_steps_matrices: list of (NUM_MODULES,3) for step1..N
#     pred_mats = []
#     for d in fb_dirs:
#         txt_path = d / TXT_NAME
#         if not txt_path.exists():
#             print(f"[WARN] Missing {TXT_NAME}: {txt_path}")
#             continue
#         try:
#             pred_mats.append(read_pred_txt_matrix(str(txt_path)))
#         except Exception as e:
#             print(f"[WARN] Failed to read txt: {txt_path} err={e}")

#     # pred_mats の個数に合わせて steps を再定義
#     steps = np.arange(0, 1 + len(pred_mats), dtype=np.int32)
#     if len(pred_mats) == 0:
#         print(f"[WARN] No valid txt files in {trial_dir}")
#         return

#     # (len(steps), NUM_MODULES, 3) を作る。step0 は 0.
#     pred_all = np.zeros((len(steps), NUM_MODULES, 3), dtype=np.float32)
#     for s in range(1, len(steps)):
#         pred_all[s] = pred_mats[s - 1]

#     out_dir = trial_dir / OUT_SUBDIR

#     for m in range(NUM_MODULES):
#         pred_series = pred_all[:, m, :]  # (steps, 3)
#         gt_lcr = gt_matrix[m] if gt_matrix is not None else None
#         title = f"{trial_name} | Module {m+1} voltage vs step"
#         out_path = out_dir / f"module{m+1:02d}.png"
#         plot_one_module(steps, pred_series, gt_lcr, title, out_path)

#     print(f"[OK] Saved {NUM_MODULES} plots -> {out_dir}")


# def process_one_root(root_path: str, signals_csv: str):
#     root = Path(root_path)
#     if not root.exists():
#         print(f"[WARN] Root not found: {root}")
#         return

#     # trial_* を拾う（trial_00_... trial_04_...）
#     trial_dirs = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("trial_")]
#     trial_dirs.sort(key=lambda p: p.name)

#     if len(trial_dirs) == 0:
#         print(f"[WARN] No trial dirs in {root}")
#         return

#     print(f"\n=== ROOT: {root} ===")
#     for tdir in trial_dirs:
#         process_one_trial(tdir, signals_csv)


# def main():
#     # signals.csv の存在確認
#     if not Path(SIGNALS_CSV).exists():
#         raise FileNotFoundError(f"signals.csv not found: {SIGNALS_CSV}")

#     for r in ROOT_FOLDERS:
#         process_one_root(r, SIGNALS_CSV)

#     print("\n[DONE] All roots processed.")


# if __name__ == "__main__":
#     main()


### 場所別プロット
# -*- coding: utf-8 -*-
"""
plot_voltage_timeseries_overlay_modules.py

root/
  trial_00_* ... trial_04_*
    fb_step_01 ... fb_step_10
      ik_pred_voltages_clipped.txt  (5行3列: [L,C,R] × 5modules)

を読み取り、
  - 横軸: step = 0..10（step0 は 0.0 を仮定）
  - 縦軸: 電圧 [V]
  - 1枚の図 = 1チャンネル(L/C/R)固定で、5モジュールをオーバープロット
  - signals.csv の対応行(i+1行目)の真値を赤い太点線で重ねる（モジュールごとに）
を行い、各 trial フォルダ内に保存する。

出力:
  trial_xx_i/voltage_time_plots_overlay_modules/left.png, center.png, right.png
"""

import re
import csv
from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# ここだけ編集すればOK
# =========================================================

ROOT_FOLDERS = [
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_mult_weight2\maxmod_5\WEIGHT0K1.0_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5",
    r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_mult_weight2\maxmod_5\WEIGHT1000K1.0_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5",
]

SIGNALS_CSV = r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\devision_net\devnet_data_new\5module_dataset_max_DAC_weight2\signals.csv"

NUM_MODULES = 5
TXT_NAME = "ik_pred_voltages_clipped.txt"

OUT_SUBDIR = "clipped_voltage_time_plots_overlay_modules"

# y軸固定したいなら True（クリップ済みなら見やすい）
FIX_YLIM_0_5 = False


# =========================================================
# ユーティリティ
# =========================================================

def parse_trial_index(trial_folder_name: str) -> Optional[int]:
    """
    trial_*_i の最後の i を取り出す。
    例:
      trial_00_3 -> 3
      trial_04_12 -> 12
    """
    m = re.search(r"_([0-9]+)$", trial_folder_name)
    if m:
        return int(m.group(1))

    m = re.search(r"^trial_[0-9]+_([0-9]+)", trial_folder_name)
    if m:
        return int(m.group(1))

    return None


def read_signals_csv_row(csv_path: str, row_index_0based_after_header: int) -> np.ndarray:
    """
    signals.csv の (header除外後) row_index を読み、(NUM_MODULES, 3) の [L,C,R] にして返す。
    columns: L1,C1,R1,L2,C2,R2,...,L5,C5,R5
    """
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        _ = next(reader)  # header
        rows = list(reader)

    if row_index_0based_after_header < 0 or row_index_0based_after_header >= len(rows):
        raise IndexError(
            f"signals.csv row out of range: index={row_index_0based_after_header}, "
            f"available=0..{len(rows)-1}"
        )

    row = rows[row_index_0based_after_header]
    vals = np.array([float(x) for x in row], dtype=np.float32)

    expected_cols = NUM_MODULES * 3
    if vals.size < expected_cols:
        raise ValueError(f"signals.csv columns too few: got {vals.size}, expected >= {expected_cols}")

    return vals[:expected_cols].reshape(NUM_MODULES, 3)


def read_pred_txt_matrix(txt_path: Path) -> np.ndarray:
    """
    ik_pred_voltages_clipped.txt を読み、(NUM_MODULES, 3) float32 で返す。
    """
    arr = np.loadtxt(str(txt_path), dtype=np.float32)
    if arr.shape != (NUM_MODULES, 3):
        raise ValueError(f"Unexpected txt shape at {txt_path}: got {arr.shape}, expected {(NUM_MODULES, 3)}")
    return arr


def sorted_fb_step_dirs(trial_dir: Path) -> List[Path]:
    dirs = []
    for p in trial_dir.iterdir():
        if p.is_dir() and re.match(r"^fb_step_[0-9]{2}$", p.name):
            dirs.append(p)

    def key_fn(path: Path) -> int:
        m = re.search(r"([0-9]{2})$", path.name)
        return int(m.group(1)) if m else 10**9

    dirs.sort(key=key_fn)
    return dirs


def plot_overlay_modules_one_channel(
    steps: np.ndarray,
    pred_all: np.ndarray,   # shape (T, NUM_MODULES, 3)
    gt_matrix: Optional[np.ndarray],  # shape (NUM_MODULES, 3)
    chan_idx: int,          # 0=L,1=C,2=R
    chan_name: str,
    title: str,
    out_path: Path,
):
    """
    1チャンネル固定で、5モジュールを同一図にオーバープロット
    """
    plt.figure(figsize=(7.5, 4.5))

    # 予測: moduleごとに1本
    for m in range(NUM_MODULES):
        plt.plot(
            steps,
            pred_all[:, m, chan_idx],
            marker="o",
            label=f"Pred M{m+1}",
        )

    # 真値: moduleごとに水平線（赤太点線）
    if gt_matrix is not None:
        for m in range(NUM_MODULES):
            gt_val = float(gt_matrix[m, chan_idx])
            plt.plot(
                steps,
                np.full_like(steps, gt_val, dtype=np.float32),
                "r:",
                linewidth=3,
                label=f"GT M{m+1}" if m == 0 else None,  # 凡例が増えすぎるので最初だけ
            )

    plt.xlabel("Step (0-10)")
    plt.ylabel("Voltage [V]")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlim(int(steps.min()), int(steps.max()))
    if FIX_YLIM_0_5:
        plt.ylim(0.0, 5.0)

    # 凡例は Pred 5本 + GT(代表1本) 程度に抑える
    plt.legend(ncol=3, fontsize=9)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


# =========================================================
# メイン処理
# =========================================================

def process_one_trial(trial_dir: Path, signals_csv: str):
    trial_name = trial_dir.name
    trial_i = parse_trial_index(trial_name)

    gt_matrix = None
    if trial_i is not None:
        try:
            # i+1行目（ヘッダ除外後0-basedでi行目）
            gt_matrix = read_signals_csv_row(signals_csv, trial_i - 1)
        except Exception as e:
            print(f"[WARN] Failed to load GT from signals.csv for {trial_name} (i={trial_i}): {e}")
            gt_matrix = None
    else:
        print(f"[WARN] Could not parse trial index i from folder name: {trial_name}")

    fb_dirs = sorted_fb_step_dirs(trial_dir)
    if len(fb_dirs) == 0:
        print(f"[WARN] No fb_step_XX dirs found in {trial_dir}")
        return

    pred_mats = []
    for d in fb_dirs:
        txt_path = d / TXT_NAME
        if not txt_path.exists():
            print(f"[WARN] Missing {TXT_NAME}: {txt_path}")
            continue
        try:
            pred_mats.append(read_pred_txt_matrix(txt_path))
        except Exception as e:
            print(f"[WARN] Failed to read txt: {txt_path} err={e}")

    if len(pred_mats) == 0:
        print(f"[WARN] No valid txt files in {trial_dir}")
        return

    # steps: step0 を追加
    steps = np.arange(0, 1 + len(pred_mats), dtype=np.int32)

    # pred_all: (T, M, 3) / step0は0
    pred_all = np.zeros((len(steps), NUM_MODULES, 3), dtype=np.float32)
    for s in range(1, len(steps)):
        pred_all[s] = pred_mats[s - 1]

    out_dir = trial_dir / OUT_SUBDIR

    # L/C/R 別に 3枚
    channels = [(0, "left"), (1, "center"), (2, "right")]
    for chan_idx, chan_name in channels:
        title = f"{trial_name} | {chan_name.upper()} | overlay 5 modules"
        out_path = out_dir / f"{chan_name}.png"
        plot_overlay_modules_one_channel(
            steps=steps,
            pred_all=pred_all,
            gt_matrix=gt_matrix,
            chan_idx=chan_idx,
            chan_name=chan_name,
            title=title,
            out_path=out_path,
        )

    print(f"[OK] Saved 3 plots (L/C/R overlay modules) -> {out_dir}")


def process_one_root(root_path: str, signals_csv: str):
    root = Path(root_path)
    if not root.exists():
        print(f"[WARN] Root not found: {root}")
        return

    trial_dirs = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("trial_")]
    trial_dirs.sort(key=lambda p: p.name)

    if len(trial_dirs) == 0:
        print(f"[WARN] No trial dirs in {root}")
        return

    print(f"\n=== ROOT: {root} ===")
    for tdir in trial_dirs:
        process_one_trial(tdir, signals_csv)


def main():
    if not Path(SIGNALS_CSV).exists():
        raise FileNotFoundError(f"signals.csv not found: {SIGNALS_CSV}")

    for r in ROOT_FOLDERS:
        process_one_root(r, SIGNALS_CSV)

    print("\n[DONE] All roots processed.")


if __name__ == "__main__":
    main()
