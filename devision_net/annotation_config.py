from pathlib import Path
import json

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

old_json = str(_PROJECT_ROOT.parent / "SMR_control/devision_net/devnet_data_new/all_dataset/annotations.json")
new_json = str(_PROJECT_ROOT / "devision_net/devnet_data_new/all_dataset/annotations.json")

with open(old_json, "r", encoding="utf-8") as f:
    old_data = json.load(f)

with open(new_json, "r", encoding="utf-8") as f:
    new_data = json.load(f)

print("=== OLD annotations sample ===")
print(old_data["annotations"][0])

print("\n=== NEW annotations sample ===")
print(new_data["annotations"][0])
