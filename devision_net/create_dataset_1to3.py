from pathlib import Path
import glob
import json
import os
import re
import shutil
from datetime import datetime

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


WORKSPACE = str(_PROJECT_ROOT)
ROOT = os.path.join(WORKSPACE, "devision_net", "devnet_data_new")
JSON_DIR = os.path.join(ROOT, "jsons")
OUTPUT_DIR = os.path.join(ROOT, "all_dataset_1to3")
JPEG_DIR = os.path.join(OUTPUT_DIR, "JPEGImages")


def find_image(root, stem):
    candidates = []
    for folder in (os.path.join(ROOT, "all_dataset", "JPEGImages"), ROOT):
        candidates.extend(glob.glob(os.path.join(folder, "**", stem + ".*"), recursive=True))

    for candidate in candidates:
        if os.path.splitext(candidate)[1].lower() in (".jpg", ".jpeg", ".png"):
            return candidate
    return None


def polygon_points(shape):
    shape_type = shape.get("shape_type", "polygon")
    points = shape.get("points", [])

    if shape_type == "rectangle":
        if len(points) < 2:
            raise ValueError("rectangle needs at least 2 points")
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        flat = [x1, y1, x2, y1, x2, y2, x1, y2]
    else:
        flat = [coordinate for point in points for coordinate in (float(point[0]), float(point[1]))]

    if len(flat) < 6:
        raise ValueError("shape has too few points")
    return flat


def bbox_and_area(segmentation, width, height):
    xs = segmentation[0::2]
    ys = segmentation[1::2]

    x1 = max(0.0, min(width, min(xs)))
    y1 = max(0.0, min(height, min(ys)))
    x2 = max(0.0, min(width, max(xs)))
    y2 = max(0.0, min(height, max(ys)))

    bbox = [round(x1, 2), round(y1, 2), round(max(0.0, x2 - x1), 2), round(max(0.0, y2 - y1), 2)]

    doubled_area = 0.0
    for index in range(0, len(segmentation), 2):
        next_index = (index + 2) % len(segmentation)
        doubled_area += segmentation[index] * segmentation[next_index + 1]
        doubled_area -= segmentation[next_index] * segmentation[index + 1]
    area = abs(doubled_area) / 2.0
    if area == 0.0:
        area = bbox[2] * bbox[3]
    return bbox, round(area, 2)


def main():
    os.makedirs(JPEG_DIR, exist_ok=True)

    json_files = []
    for path in glob.glob(os.path.join(JSON_DIR, "*.json")):
        match = re.match(r"^([1-3])-(\d+)\.json$", os.path.basename(path))
        if match:
            json_files.append((int(match.group(1)), int(match.group(2)), path))
    json_files.sort(key=lambda item: (item[0], item[1]))

    categories = [{"supercategory": None, "id": 0, "name": "module"}]
    coco = {
        "info": {
            "description": "LabelMe annotations for module indices 1 to 3",
            "url": None,
            "version": None,
            "year": datetime.now().year,
            "contributor": None,
            "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
        "licenses": 1,
        "images": [],
        "type": "instances",
        "annotations": [],
        "categories": categories,
    }

    missing_images = []
    skipped_shapes = []

    for image_id, (_, _, json_path) in enumerate(json_files):
        with open(json_path, "r", encoding="utf-8") as file:
            labelme = json.load(file)

        stem = os.path.splitext(os.path.basename(json_path))[0]
        source_image = find_image(ROOT, stem)
        if source_image is None:
            missing_images.append(stem)
            continue

        image_extension = os.path.splitext(source_image)[1].lower()
        output_name = stem + (image_extension if image_extension in (".jpg", ".jpeg", ".png") else ".jpg")
        shutil.copy2(source_image, os.path.join(JPEG_DIR, output_name))

        width = int(labelme.get("imageWidth", 400))
        height = int(labelme.get("imageHeight", 400))
        coco["images"].append({
            "license": 0,
            "url": None,
            "file_name": os.path.join("JPEGImages", output_name).replace("\\", "/"),
            "height": height,
            "width": width,
            "date_captured": None,
            "id": image_id,
        })

        for shape in labelme.get("shapes", []):
            label = shape.get("label")
            if label != "module":
                skipped_shapes.append((stem, label))
                continue

            try:
                segmentation = polygon_points(shape)
                bbox, area = bbox_and_area(segmentation, width, height)
            except (TypeError, ValueError) as error:
                skipped_shapes.append((stem, f"invalid {shape.get('shape_type')}: {error}"))
                continue

            coco["annotations"].append({
                "id": len(coco["annotations"]),
                "image_id": image_id,
                "category_id": 0,
                "segmentation": [segmentation],
                "area": area,
                "bbox": bbox,
                "iscrowd": 0,
            })

    annotation_path = os.path.join(OUTPUT_DIR, "annotations.json")
    with open(annotation_path, "w", encoding="utf-8") as file:
        json.dump(coco, file, ensure_ascii=False, indent=2)

    print(f"created: {annotation_path}")
    print(f"images: {len(coco['images'])}")
    print(f"annotations: {len(coco['annotations'])}")
    print(f"missing images: {len(missing_images)}")
    if missing_images:
        print("missing:", missing_images)
    if skipped_shapes:
        print("skipped shapes:", skipped_shapes)


if __name__ == "__main__":
    main()
