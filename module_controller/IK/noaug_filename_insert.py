import csv
from pathlib import Path

# 元の signals.csv（データ拡張なし）
INPUT_CSV = Path(r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\module_controller\IK\1module_babbling_data\normal\roi\signals.csv")
# filename列追加後の出力CSV
OUTPUT_CSV = Path(r"C:\Users\ishiz\Documents\Akamine_workspace\master_thesis_2025\SMR_control_3D\module_controller\IK\1module_babbling_data\normal\roi\signals_with_filename.csv")

with open(INPUT_CSV, "r", newline="") as f_in:
    reader = csv.DictReader(f_in)
    fieldnames = ["filename"] + reader.fieldnames  # filename列を先頭に追加
    rows = list(reader)

# filename列を追加
for idx, row in enumerate(rows):
    row["filename"] = f"{idx+1}.png"  # 1.png, 2.png, 3.png, ...

# CSV書き出し
with open(OUTPUT_CSV, "w", newline="") as f_out:
    writer = csv.DictWriter(f_out, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"[INFO] filename列を追加したCSVを保存: {OUTPUT_CSV}")