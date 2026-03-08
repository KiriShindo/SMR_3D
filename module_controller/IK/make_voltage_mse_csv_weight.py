# -*- coding: utf-8 -*-
import re
from pathlib import Path

import numpy as np
import pandas as pd


# =========================
# EDIT HERE: only this path
# =========================
COND_DIR = Path(r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_weight\maxmod_1_4-1\WEIGHT0K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5")

FB_STEP_DIRNAME = "fb_step_10"
PRED_TXT_NAME = "ik_pred_voltages_clipped.txt"

# trial folder must be: trial_00_[n] where [n] is integer
TRIAL_DIR_RE = re.compile(r"^trial_\d+_(?P<n>\d+)$")

# parse m from "...maxmod_[m]..." or "...maxmod_[m]_4-1..."
MAXMOD_RE = re.compile(r"maxmod_(?P<m>\d+)")


# =========================
# Utils
# =========================
def find_smr_root(cond_dir: Path) -> Path:
    p = cond_dir.resolve()
    for up in [p] + list(p.parents):
        if up.name == "SMR_control_3D":
            return up
    raise ValueError(f"Could not find 'SMR_control_3D' root from: {cond_dir}")


def extract_m_from_cond_dir(cond_dir: Path) -> int:
    s = str(cond_dir)
    m = MAXMOD_RE.search(s)
    if not m:
        raise ValueError(f"Could not parse m from path (expected 'maxmod_[m]'): {cond_dir}")
    return int(m.group("m"))


def is_weight_mode(cond_dir: Path) -> bool:
    # 判定は「パスに IK_only_result_multi_weight が含まれるか」で十分堅い
    return "IK_only_result_multi_weight" in str(cond_dir)


def build_signals_csv_path(cond_dir: Path, m: int) -> Path:
    """
    non-weight:
      ...\devision_net\devnet_data_new\[m]module_dataset_max_DAC\signals.csv

    weight:
      ...\devision_net\devnet_data_new\[m]module_dataset_max_DAC_weight2\signals.csv
    """
    smr_root = find_smr_root(cond_dir)
    base = smr_root / "devision_net" / "devnet_data_new"

    if is_weight_mode(cond_dir):
        dataset_dir = base / f"{m}module_dataset_max_DAC_weight2"
    else:
        dataset_dir = base / f"{m}module_dataset_max_DAC"

    return dataset_dir / "signals.csv"


def read_pred_voltages(pred_txt: Path) -> np.ndarray:
    arr = np.loadtxt(pred_txt, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 3:
        raise ValueError(f"Expected (M,3) but got {arr.shape}: {pred_txt}")
    return arr


def load_target_voltages_from_signals(signals_csv_path: Path, n: int, max_module: int) -> np.ndarray:
    """
    n -> row index = n-1
    columns: L1,C1,R1,L2,C2,R2,... up to max_module
    """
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


# ---- metrics ----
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


# =========================
# Main
# =========================
def main():
    if not COND_DIR.exists():
        raise FileNotFoundError(COND_DIR)

    # auto m (and max module)
    m = extract_m_from_cond_dir(COND_DIR)
    max_module = m

    # auto signals.csv (switch by weight mode)
    signals_csv = build_signals_csv_path(COND_DIR, m)
    if not signals_csv.exists():
        raise FileNotFoundError(f"signals.csv not found (auto): {signals_csv}")

    print(f"[INFO] COND_DIR     = {COND_DIR}")
    print(f"[INFO] mode         = {'weight' if is_weight_mode(COND_DIR) else 'non-weight'}")
    print(f"[INFO] maxmod m      = {m}")
    print(f"[INFO] signals.csv   = {signals_csv}")

    # scan trials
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
        pred_txt = tr_dir / FB_STEP_DIRNAME / PRED_TXT_NAME
        if not pred_txt.exists():
            print(f"[WARN] missing pred txt (skip): {pred_txt}")
            continue

        pred = read_pred_voltages(pred_txt)  # (Mp,3)
        targ = load_target_voltages_from_signals(signals_csv, n, max_module=max_module)  # (m,3)

        # align
        M = min(pred.shape[0], targ.shape[0], max_module)
        pred = pred[:M, :]
        targ = targ[:M, :]

        # per-trial metrics
        mse_L = mse_1d(pred[:, 0], targ[:, 0])
        mse_C = mse_1d(pred[:, 1], targ[:, 1])
        mse_R = mse_1d(pred[:, 2], targ[:, 2])
        mse_all = mse_1d(pred.reshape(-1), targ.reshape(-1))

        mae_L = mae_1d(pred[:, 0], targ[:, 0])
        mae_C = mae_1d(pred[:, 1], targ[:, 1])
        mae_R = mae_1d(pred[:, 2], targ[:, 2])
        mae_all = mae_1d(pred.reshape(-1), targ.reshape(-1))

        rows.append({
            "trial_dir": tr_dir.name,
            "n": n,
            "fb_step": FB_STEP_DIRNAME,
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
        raise RuntimeError("No valid trials found (maybe name mismatch or missing files).")

    df_long = pd.DataFrame(rows)

    # aggregation over trials
    aL_mse = df_long["mse_left"].to_numpy(np.float64)
    aC_mse = df_long["mse_center"].to_numpy(np.float64)
    aR_mse = df_long["mse_right"].to_numpy(np.float64)
    aA_mse = df_long["mse_all_lcr"].to_numpy(np.float64)

    aL_mae = df_long["mae_left"].to_numpy(np.float64)
    aC_mae = df_long["mae_center"].to_numpy(np.float64)
    aR_mae = df_long["mae_right"].to_numpy(np.float64)
    aA_mae = df_long["mae_all_lcr"].to_numpy(np.float64)

    df_summary = pd.DataFrame([{
        "cond_dir": str(COND_DIR),
        "mode": "weight" if is_weight_mode(COND_DIR) else "non-weight",
        "signals_csv": str(signals_csv),
        "n_trials_used": int(len(df_long)),
        "fb_step": FB_STEP_DIRNAME,
        "maxmod_m": int(m),

        # MSE stats
        "mse_left_mean": float(np.mean(aL_mse)),
        "mse_left_std": pop_std(aL_mse),
        "mse_center_mean": float(np.mean(aC_mse)),
        "mse_center_std": pop_std(aC_mse),
        "mse_right_mean": float(np.mean(aR_mse)),
        "mse_right_std": pop_std(aR_mse),
        "mse_all_lcr_mean": float(np.mean(aA_mse)),
        "mse_all_lcr_std": pop_std(aA_mse),

        # MAE stats
        "mae_left_mean": float(np.mean(aL_mae)),
        "mae_left_std": pop_std(aL_mae),
        "mae_center_mean": float(np.mean(aC_mae)),
        "mae_center_std": pop_std(aC_mae),
        "mae_right_mean": float(np.mean(aR_mae)),
        "mae_right_std": pop_std(aR_mae),
        "mae_all_lcr_mean": float(np.mean(aA_mae)),
        "mae_all_lcr_std": pop_std(aA_mae),
    }])

    # outputs (same behavior: save under COND_DIR)
    out_long = COND_DIR / "voltage_error_long.csv"
    out_sum = COND_DIR / "voltage_error_summary.csv"
    df_long.to_csv(out_long, index=False, encoding="utf-8-sig")
    df_summary.to_csv(out_sum, index=False, encoding="utf-8-sig")

    print(f"[OK] long    -> {out_long}")
    print(f"[OK] summary -> {out_sum}")


if __name__ == "__main__":
    main()
