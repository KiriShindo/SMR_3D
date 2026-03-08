# # -*- coding: utf-8 -*-
# import re
# from pathlib import Path

# import numpy as np
# import pandas as pd


# # =========================
# # EDIT HERE: only this path
# # =========================
# COND_DIR = Path(r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5")

# FB_STEP_DIRNAME = "fb_step_10"
# PRED_TXT_NAME = "ik_pred_voltages_clipped.txt"

# # trial folder must be: trial_00_[n]
# TRIAL_DIR_RE = re.compile(r"^trial_\d+_(?P<n>\d+)$")

# # cond path must contain: \maxmod_[m]\
# MAXMOD_RE = re.compile(r"maxmod_(?P<m>\d+)")


# # =========================
# # Utils
# # =========================

# def extract_m_from_cond_dir(cond_dir: Path) -> int:
#     s = str(cond_dir)
#     m = MAXMOD_RE.search(s)
#     if not m:
#         raise ValueError(f"Could not parse m from path (expected 'maxmod_[m]'): {cond_dir}")
#     return int(m.group("m"))


# def build_signals_csv_path(cond_dir: Path, m: int) -> Path:
#     """
#     Auto:
#       ...SMR_control_3D\IK_only_result_multi\maxmod_[m]\...
#     -> ...SMR_control_3D\devision_net\devnet_data_new_new\[m]module_dataset_max_DAC\signals.csv
#     """
#     p = cond_dir.resolve()
#     smr_root = None
#     for up in [p] + list(p.parents):
#         if up.name == "SMR_control_3D":
#             smr_root = up
#             break
#     if smr_root is None:
#         raise ValueError(f"Could not find 'SMR_control_3D' root from: {cond_dir}")

#     return smr_root / "devision_net" / "devnet_data_new_new" / f"{m}module_dataset_max_DAC" / "signals.csv"


# def read_pred_voltages(pred_txt: Path) -> np.ndarray:
#     arr = np.loadtxt(pred_txt, dtype=np.float32)
#     if arr.ndim == 1:
#         arr = arr.reshape(1, -1)
#     if arr.shape[1] != 3:
#         raise ValueError(f"Expected (M,3) but got {arr.shape}: {pred_txt}")
#     return arr


# def load_target_voltages_from_signals(signals_csv_path: Path, n: int, max_module: int) -> np.ndarray:
#     df = pd.read_csv(signals_csv_path, header=0)

#     row_idx = n - 1
#     if row_idx < 0 or row_idx >= len(df):
#         raise IndexError(f"row_idx out of range: n={n}, row_idx={row_idx}, len={len(df)}")

#     row = df.iloc[row_idx]
#     out = np.zeros((max_module, 3), dtype=np.float32)

#     for mm in range(1, max_module + 1):
#         colL, colC, colR = f"L{mm}", f"C{mm}", f"R{mm}"
#         if colL in df.columns and pd.notna(row[colL]):
#             out[mm - 1, 0] = float(row[colL])
#         if colC in df.columns and pd.notna(row[colC]):
#             out[mm - 1, 1] = float(row[colC])
#         if colR in df.columns and pd.notna(row[colR]):
#             out[mm - 1, 2] = float(row[colR])

#     return out


# # ---- error metrics ----

# def mse_1d(a: np.ndarray, b: np.ndarray) -> float:
#     a = a.astype(np.float64)
#     b = b.astype(np.float64)
#     return float(np.mean((a - b) ** 2))


# def mae_1d(a: np.ndarray, b: np.ndarray) -> float:
#     a = a.astype(np.float64)
#     b = b.astype(np.float64)
#     return float(np.mean(np.abs(a - b)))


# def pop_std(x: np.ndarray) -> float:
#     return float(np.std(x.astype(np.float64), ddof=0))


# # =========================
# # Main
# # =========================

# def main():
#     if not COND_DIR.exists():
#         raise FileNotFoundError(COND_DIR)

#     # ---- auto m ----
#     m = extract_m_from_cond_dir(COND_DIR)
#     max_module = m

#     # ---- auto signals.csv ----
#     signals_csv = build_signals_csv_path(COND_DIR, m)
#     if not signals_csv.exists():
#         raise FileNotFoundError(f"signals.csv not found (auto): {signals_csv}")

#     print(f"[INFO] COND_DIR    = {COND_DIR}")
#     print(f"[INFO] maxmod m    = {m}")
#     print(f"[INFO] signals.csv = {signals_csv}")

#     trial_dirs = sorted([p for p in COND_DIR.iterdir() if p.is_dir() and p.name.startswith("trial_")])
#     if not trial_dirs:
#         raise RuntimeError(f"No trial_* folders under: {COND_DIR}")

#     rows = []

#     for tr_dir in trial_dirs:
#         mtr = TRIAL_DIR_RE.match(tr_dir.name)
#         if not mtr:
#             print(f"[WARN] trial dir name not matched (skip): {tr_dir.name}")
#             continue

#         n = int(mtr.group("n"))
#         pred_txt = tr_dir / FB_STEP_DIRNAME / PRED_TXT_NAME
#         if not pred_txt.exists():
#             print(f"[WARN] missing pred txt (skip): {pred_txt}")
#             continue

#         pred = read_pred_voltages(pred_txt)  # (Mp,3)
#         targ = load_target_voltages_from_signals(signals_csv, n, max_module=max_module)  # (m,3)

#         # align
#         M = min(pred.shape[0], targ.shape[0], max_module)
#         pred = pred[:M, :]
#         targ = targ[:M, :]

#         # ---- per-trial metrics ----
#         mse_L = mse_1d(pred[:, 0], targ[:, 0])
#         mse_C = mse_1d(pred[:, 1], targ[:, 1])
#         mse_R = mse_1d(pred[:, 2], targ[:, 2])
#         mse_all = mse_1d(pred.reshape(-1), targ.reshape(-1))

#         mae_L = mae_1d(pred[:, 0], targ[:, 0])
#         mae_C = mae_1d(pred[:, 1], targ[:, 1])
#         mae_R = mae_1d(pred[:, 2], targ[:, 2])
#         mae_all = mae_1d(pred.reshape(-1), targ.reshape(-1))

#         rows.append({
#             "trial_dir": tr_dir.name,
#             "n": n,
#             "fb_step": FB_STEP_DIRNAME,
#             "max_module_used": int(M),

#             # MSE
#             "mse_left": mse_L,
#             "mse_center": mse_C,
#             "mse_right": mse_R,
#             "mse_all_lcr": mse_all,

#             # MAE (absolute error)
#             "mae_left": mae_L,
#             "mae_center": mae_C,
#             "mae_right": mae_R,
#             "mae_all_lcr": mae_all,
#         })

#     if not rows:
#         raise RuntimeError("No valid trials found.")

#     df_long = pd.DataFrame(rows)

#     # ===== aggregation =====

#     aL_mse = df_long["mse_left"].to_numpy()
#     aC_mse = df_long["mse_center"].to_numpy()
#     aR_mse = df_long["mse_right"].to_numpy()
#     aA_mse = df_long["mse_all_lcr"].to_numpy()

#     aL_mae = df_long["mae_left"].to_numpy()
#     aC_mae = df_long["mae_center"].to_numpy()
#     aR_mae = df_long["mae_right"].to_numpy()
#     aA_mae = df_long["mae_all_lcr"].to_numpy()

#     df_summary = pd.DataFrame([{
#         "cond_dir": str(COND_DIR),
#         "signals_csv": str(signals_csv),
#         "n_trials_used": int(len(df_long)),
#         "fb_step": FB_STEP_DIRNAME,
#         "maxmod_m": int(m),

#         # ===== MSE =====
#         "mse_left_mean": float(np.mean(aL_mse)),
#         "mse_left_std": pop_std(aL_mse),
#         "mse_center_mean": float(np.mean(aC_mse)),
#         "mse_center_std": pop_std(aC_mse),
#         "mse_right_mean": float(np.mean(aR_mse)),
#         "mse_right_std": pop_std(aR_mse),
#         "mse_all_lcr_mean": float(np.mean(aA_mse)),
#         "mse_all_lcr_std": pop_std(aA_mse),

#         # ===== MAE =====
#         "mae_left_mean": float(np.mean(aL_mae)),
#         "mae_left_std": pop_std(aL_mae),
#         "mae_center_mean": float(np.mean(aC_mae)),
#         "mae_center_std": pop_std(aC_mae),
#         "mae_right_mean": float(np.mean(aR_mae)),
#         "mae_right_std": pop_std(aR_mae),
#         "mae_all_lcr_mean": float(np.mean(aA_mae)),
#         "mae_all_lcr_std": pop_std(aA_mae),
#     }])

#     out_long = COND_DIR / "voltage_error_long.csv"
#     out_sum = COND_DIR / "voltage_error_summary.csv"

#     df_long.to_csv(out_long, index=False, encoding="utf-8-sig")
#     df_summary.to_csv(out_sum, index=False, encoding="utf-8-sig")

#     print(f"[OK] long    -> {out_long}")
#     print(f"[OK] summary -> {out_sum}")


# if __name__ == "__main__":
#     main()




# -*- coding: utf-8 -*-
import re
from pathlib import Path

import numpy as np
import pandas as pd


# =========================
# EDIT HERE: only this path
# =========================
COND_DIR = Path(r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_5\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5")

# fb_step range you want to evaluate (00 is virtual)
STEP_MIN = 0
STEP_MAX = 10

PRED_TXT_NAME = "ik_pred_voltages_clipped.txt"

# trial folder must be: trial_00_[n]
TRIAL_DIR_RE = re.compile(r"^trial_\d+_(?P<n>\d+)$")

# cond path must contain: \maxmod_[m]\
MAXMOD_RE = re.compile(r"maxmod_(?P<m>\d+)")


# =========================
# Utils
# =========================

def extract_m_from_cond_dir(cond_dir: Path) -> int:
    s = str(cond_dir)
    m = MAXMOD_RE.search(s)
    if not m:
        raise ValueError(f"Could not parse m from path (expected 'maxmod_[m]'): {cond_dir}")
    return int(m.group("m"))


def build_signals_csv_path(cond_dir: Path, m: int) -> Path:
    """
    Auto:
      ...SMR_control_3D\IK_only_result_multi\maxmod_[m]\...
    -> ...SMR_control_3D\devision_net\devnet_data_new_new\[m]module_dataset_max_DAC\signals.csv
    """
    p = cond_dir.resolve()
    smr_root = None
    for up in [p] + list(p.parents):
        if up.name == "SMR_control_3D":
            smr_root = up
            break
    if smr_root is None:
        raise ValueError(f"Could not find 'SMR_control_3D' root from: {cond_dir}")

    return smr_root / "devision_net" / "devnet_data_new_new" / f"{m}module_dataset_max_DAC" / "signals.csv"


def read_pred_voltages(pred_txt: Path) -> np.ndarray:
    arr = np.loadtxt(pred_txt, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 3:
        raise ValueError(f"Expected (M,3) but got {arr.shape}: {pred_txt}")
    return arr


def load_target_voltages_from_signals(signals_csv_path: Path, n: int, max_module: int) -> np.ndarray:
    df = pd.read_csv(signals_csv_path, header=0)

    row_idx = n - 1
    if row_idx < 0 or row_idx >= len(df):
        raise IndexError(f"row_idx out of range: n={n}, row_idx={row_idx}, len={len(df)}")

    row = df.iloc[row_idx]
    out = np.zeros((max_module, 3), dtype=np.float32)

    for mm in range(1, max_module + 1):
        colL, colC, colR = f"L{mm}", f"C{mm}", f"R{mm}"
        if colL in df.columns and pd.notna(row[colL]):
            out[mm - 1, 0] = float(row[colL])
        if colC in df.columns and pd.notna(row[colC]):
            out[mm - 1, 1] = float(row[colC])
        if colR in df.columns and pd.notna(row[colR]):
            out[mm - 1, 2] = float(row[colR])

    return out


# ---- error metrics ----

def mse_1d(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.mean((a - b) ** 2))


def mae_1d(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return float(np.mean(np.abs(a - b)))


def pop_std(x: np.ndarray) -> float:
    return float(np.std(x.astype(np.float64), ddof=0))


def fb_step_dirname(step: int) -> str:
    # fb_step_01 ... fb_step_10 形式に揃える（10は fb_step_10 になる）
    return f"fb_step_{step:02d}"


# =========================
# Main
# =========================

def main():
    if not COND_DIR.exists():
        raise FileNotFoundError(COND_DIR)

    # ---- auto m ----
    m = extract_m_from_cond_dir(COND_DIR)
    max_module = m

    # ---- auto signals.csv ----
    signals_csv = build_signals_csv_path(COND_DIR, m)
    if not signals_csv.exists():
        raise FileNotFoundError(f"signals.csv not found (auto): {signals_csv}")

    print(f"[INFO] COND_DIR    = {COND_DIR}")
    print(f"[INFO] maxmod m    = {m}")
    print(f"[INFO] signals.csv = {signals_csv}")
    print(f"[INFO] steps       = {STEP_MIN:02d}..{STEP_MAX:02d} (00 is virtual zeros)")

    trial_dirs = sorted([p for p in COND_DIR.iterdir() if p.is_dir() and p.name.startswith("trial_")])
    if not trial_dirs:
        raise RuntimeError(f"No trial_* folders under: {COND_DIR}")

    rows = []

    for tr_dir in trial_dirs:
        mtr = TRIAL_DIR_RE.match(tr_dir.name)
        if not mtr:
            print(f"[WARN] trial dir name not matched (skip): {tr_dir.name}")
            continue

        n = int(mtr.group("n"))
        targ_full = load_target_voltages_from_signals(signals_csv, n, max_module=max_module)  # (m,3)

        for step in range(STEP_MIN, STEP_MAX + 1):
            step_name = fb_step_dirname(step)

            # --- pred for each step ---
            if step == 0:
                # virtual fb_step_00: all zeros
                pred = np.zeros((max_module, 3), dtype=np.float32)
                pred_txt_path = "(virtual zeros)"
            else:
                pred_txt = tr_dir / step_name / PRED_TXT_NAME
                if not pred_txt.exists():
                    # ここは方針次第：スキップ（trial/stepが欠けてると平均が歪むのが嫌ならエラーにしても良い）
                    print(f"[WARN] missing pred txt (skip): {pred_txt}")
                    continue
                pred = read_pred_voltages(pred_txt)  # (Mp,3)
                pred_txt_path = str(pred_txt)

            # align
            targ = targ_full
            M = min(pred.shape[0], targ.shape[0], max_module)
            pred_ = pred[:M, :]
            targ_ = targ[:M, :]

            # ---- per-(trial,step) metrics ----
            mse_L = mse_1d(pred_[:, 0], targ_[:, 0])
            mse_C = mse_1d(pred_[:, 1], targ_[:, 1])
            mse_R = mse_1d(pred_[:, 2], targ_[:, 2])
            mse_all = mse_1d(pred_.reshape(-1), targ_.reshape(-1))

            mae_L = mae_1d(pred_[:, 0], targ_[:, 0])
            mae_C = mae_1d(pred_[:, 1], targ_[:, 1])
            mae_R = mae_1d(pred_[:, 2], targ_[:, 2])
            mae_all = mae_1d(pred_.reshape(-1), targ_.reshape(-1))

            rows.append({
                "trial_dir": tr_dir.name,
                "n": n,
                "fb_step": step_name,     # e.g., fb_step_03
                "step_idx": int(step),    # 0..10
                "pred_source": pred_txt_path,
                "max_module_used": int(M),

                # MSE
                "mse_left": mse_L,
                "mse_center": mse_C,
                "mse_right": mse_R,
                "mse_all_lcr": mse_all,

                # MAE
                "mae_left": mae_L,
                "mae_center": mae_C,
                "mae_right": mae_R,
                "mae_all_lcr": mae_all,
            })

    if not rows:
        raise RuntimeError("No valid (trial,step) records found.")

    df_long = pd.DataFrame(rows).sort_values(["step_idx", "trial_dir"]).reset_index(drop=True)

    # ===== aggregation by step =====
    def summarize_group(g: pd.DataFrame) -> dict:
        # 1 step分のtrial集合に対して summary 1行作る
        out = {
            "cond_dir": str(COND_DIR),
            "signals_csv": str(signals_csv),
            "fb_step": g["fb_step"].iloc[0],
            "step_idx": int(g["step_idx"].iloc[0]),
            "n_trials_used": int(len(g)),
            "maxmod_m": int(m),
        }
        for key in ["mse_left", "mse_center", "mse_right", "mse_all_lcr",
                    "mae_left", "mae_center", "mae_right", "mae_all_lcr"]:
            arr = g[key].to_numpy()
            out[f"{key}_mean"] = float(np.mean(arr))
            out[f"{key}_std"] = pop_std(arr)
        return out

    df_summary = (
        df_long.groupby("step_idx", sort=True)
        .apply(lambda g: pd.Series(summarize_group(g)))
        .reset_index(drop=True)
        .sort_values("step_idx")
        .reset_index(drop=True)
    )

    out_long = COND_DIR / "voltage_error_long_by_step.csv"
    out_sum = COND_DIR / "voltage_error_summary_by_step.csv"

    df_long.to_csv(out_long, index=False, encoding="utf-8-sig")
    df_summary.to_csv(out_sum, index=False, encoding="utf-8-sig")

    print(f"[OK] long(by step)    -> {out_long}")
    print(f"[OK] summary(by step) -> {out_sum}")


if __name__ == "__main__":
    main()
