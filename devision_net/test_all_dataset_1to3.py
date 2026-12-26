from pathlib import Path
import csv
import os
import re
import shutil

import cv2
import numpy as np
import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import ColorMode, Visualizer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


WORKSPACE = str(_PROJECT_ROOT)
DATA_ROOT = os.path.join(WORKSPACE, "devision_net", "devnet_data_new")
WEIGHTS = os.path.join(
    DATA_ROOT, "all_dataset_1to3", "prm01_train_detectron2", "model_final.pth"
)
OUTPUT_ROOT = os.path.join(DATA_ROOT, "result", "all_dataset_1to3_test")
SAMPLES_PER_MODULE = 5
SCORE_THRESHOLD = 0.5


def numeric_image_key(filename):
    match = re.fullmatch(r"(\d+)", os.path.splitext(filename)[0])
    return (0, int(match.group(1))) if match else (1, filename.lower())


def choose_evenly_spaced(files, count):
    if len(files) <= count:
        return files
    indices = np.linspace(0, len(files) - 1, count, dtype=int)
    return [files[index] for index in indices]


def build_predictor():
    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        )
    )
    cfg.MODEL.WEIGHTS = WEIGHTS
    # Keep this identical to train_detectron2.py so all trained head weights load.
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = SCORE_THRESHOLD
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return DefaultPredictor(cfg)


def main():
    if not os.path.isfile(WEIGHTS):
        raise FileNotFoundError(f"Trained weights not found: {WEIGHTS}")

    predictor = build_predictor()
    manifest_path = os.path.join(OUTPUT_ROOT, "test_manifest.csv")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    manifest_rows = []

    for module_number in (4, 5):
        roi_dir = os.path.join(
            DATA_ROOT, f"{module_number}module_dataset_max_DAC", "roi"
        )
        image_files = sorted(
            (
                filename
                for filename in os.listdir(roi_dir)
                if filename.lower().endswith((".png", ".jpg", ".jpeg"))
            ),
            key=numeric_image_key,
        )
        selected_files = choose_evenly_spaced(image_files, SAMPLES_PER_MODULE)
        module_output = os.path.join(OUTPUT_ROOT, f"{module_number}module")
        os.makedirs(module_output, exist_ok=True)

        for filename in selected_files:
            image_path = os.path.join(roi_dir, filename)
            image = cv2.imread(image_path)
            if image is None:
                print(f"[WARN] Could not read image: {image_path}")
                continue

            instances = predictor(image)["instances"].to("cpu")
            masks = instances.pred_masks.numpy().astype(np.uint8)
            scores = instances.scores.numpy()
            boxes = instances.pred_boxes.tensor.numpy()

            visualization = Visualizer(
                image[:, :, ::-1], scale=1.0, instance_mode=ColorMode.IMAGE
            ).draw_instance_predictions(instances)
            overlay = visualization.get_image()[:, :, ::-1]
            stem = os.path.splitext(filename)[0]
            cv2.imwrite(os.path.join(module_output, f"{stem}_segmentation.png"), overlay)

            masks_dir = os.path.join(module_output, f"{stem}_masks")
            if os.path.isdir(masks_dir):
                shutil.rmtree(masks_dir)
            os.makedirs(masks_dir, exist_ok=True)
            combined = np.zeros(image.shape[:2], dtype=np.uint8)
            for index, mask in enumerate(masks):
                binary_mask = mask * 255
                combined = np.maximum(combined, binary_mask)
                cv2.imwrite(
                    os.path.join(masks_dir, f"instance_{index + 1:02d}.png"),
                    binary_mask,
                )
            cv2.imwrite(os.path.join(masks_dir, "combined_mask.png"), combined)

            manifest_rows.append(
                {
                    "module": module_number,
                    "image": filename,
                    "detections": len(instances),
                    "scores": ";".join(f"{score:.4f}" for score in scores),
                    "boxes_xyxy": ";".join(
                        ",".join(f"{value:.1f}" for value in box) for box in boxes
                    ),
                }
            )
            print(
                f"module {module_number}: {filename} -> "
                f"{len(instances)} instances, saved to {module_output}"
            )

    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["module", "image", "detections", "scores", "boxes_xyxy"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Test results saved under: {OUTPUT_ROOT}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
