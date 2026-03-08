import pandas as pd
from pathlib import Path

COND_DIR = Path(r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\IK_only_result_multi_new\maxmod_1\K0.5_LOOP10_RESET0_WAIT3.0_LOOPWAIT5.0_TRIAL5")

old_long = pd.read_csv(COND_DIR / "voltage_error_long.csv")
new_long = pd.read_csv(COND_DIR / "voltage_error_long_by_step.csv")
new10 = new_long[new_long["step_idx"] == 10].copy()

m = old_long[["trial_dir","n","mae_all_lcr","max_module_used"]].merge(
    new10[["trial_dir","n","mae_all_lcr","max_module_used","pred_source"]],
    on="trial_dir",
    how="outer",
    suffixes=("_old","_new")
)

print("trial set diff")
print(" only old:", sorted(set(old_long["trial_dir"]) - set(new10["trial_dir"])))
print(" only new:", sorted(set(new10["trial_dir"]) - set(old_long["trial_dir"])))

print("\nper-trial diff (show rows where any mismatch)")
diff = m[
    m["mae_all_lcr_old"].isna() |
    m["mae_all_lcr_new"].isna() |
    (m["mae_all_lcr_old"] != m["mae_all_lcr_new"]) |
    (m["max_module_used_old"] != m["max_module_used_new"])
].sort_values("trial_dir")
print(diff.to_string(index=False))
