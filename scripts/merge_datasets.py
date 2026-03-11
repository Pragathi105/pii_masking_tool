"""
Merge multiple Kaggle PII datasets and convert annotations to YOLO .txt format.
Supports COCO JSON and Pascal VOC XML; maps all labels to unified classes:
  NAME, DATE, SSN, ADDRESS.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

import yaml


# Unified class order (must match config/pii_classes.yaml and model nc)
UNIFIED_CLASSES = ["NAME", "DATE", "SSN", "ADDRESS"]


def load_label_mapping(config_path: Path) -> dict[str, str]:
    """Load optional label_mapping from pii_classes.yaml (lowercase keys)."""
    if not config_path.exists():
        return {}
    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    mapping = data.get("label_mapping") or {}
    return {str(k).lower().strip(): str(v).strip() for k, v in mapping.items()}


def normalize_label(label: str, mapping: dict[str, str]) -> str | None:
    """Map a dataset-specific label to a unified class."""
    key = label.lower().strip()
    if key in mapping:
        return mapping[key]
    # Direct match to unified class
    if key.upper() in UNIFIED_CLASSES:
        return key.upper()
    # Try singular/plural and common variants
    for u in UNIFIED_CLASSES:
        if u.lower() in key or key in u.lower():
            return u
    return None


def coco_to_yolo_boxes(
    coco_bbox: list[float],
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Convert COCO [x_min, y_min, width, height] to YOLO normalized (x_center, y_center, w, h)."""
    x_min, y_min, w, h = coco_bbox
    if img_w <= 0 or img_h <= 0:
        return 0.5, 0.5, 0.01, 0.01
    x_center = (x_min + w / 2) / img_w
    y_center = (y_min + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return (
        max(0, min(1, x_center)),
        max(0, min(1, y_center)),
        max(1e-6, min(1, nw)),
        max(1e-6, min(1, nh)),
    )


def voc_to_yolo_boxes(
    xmin: int,
    ymin: int,
    xmax: int,
    ymax: int,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Convert VOC (xmin, ymin, xmax, ymax) to YOLO normalized (x_center, y_center, w, h)."""
    if img_w <= 0 or img_h <= 0:
        return 0.5, 0.5, 0.01, 0.01
    w = xmax - xmin
    h = ymax - ymin
    x_center = (xmin + w / 2) / img_w
    y_center = (ymin + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return (
        max(0, min(1, x_center)),
        max(0, min(1, y_center)),
        max(1e-6, min(1, nw)),
        max(1e-6, min(1, nh)),
    )


def convert_coco_dataset(
    coco_json: Path,
    images_dir: Path,
    out_images: Path,
    out_labels: Path,
    label_mapping: dict[str, str],
    copy_images: bool = True,
) -> int:
    """
    Convert a COCO-format annotation file to YOLO .txt per image.
    Returns number of images written.
    """
    with open(coco_json, encoding="utf-8") as f:
        coco = json.load(f)
    id_to_cat = {c["id"]: c["name"] for c in coco.get("categories", [])}
    id_to_img = {im["id"]: im for im in coco.get("images", [])}
    # Group annotations by image_id
    by_image: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for ann in coco.get("annotations", []):
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        bbox = ann.get("bbox")
        if img_id is None or cat_id is None or not bbox or len(bbox) != 4:
            continue
        img_info = id_to_img.get(img_id)
        if not img_info:
            continue
        img_w = int(img_info.get("width", 0)) or 1
        img_h = int(img_info.get("height", 0)) or 1
        label_name = id_to_cat.get(cat_id, "")
        unified = normalize_label(label_name, label_mapping)
        if unified is None:
            continue
        class_id = UNIFIED_CLASSES.index(unified)
        xc, yc, nw, nh = coco_to_yolo_boxes(bbox, img_w, img_h)
        by_image.setdefault(img_id, []).append((class_id, xc, yc, nw, nh))
    out_labels.mkdir(parents=True, exist_ok=True)
    count = 0
    for img_info in coco.get("images", []):
        img_id = img_info["id"]
        file_name = img_info.get("file_name", f"{img_id}.jpg")
        stem = Path(file_name).stem
        src = images_dir / file_name
        if not src.exists():
            src = images_dir / (stem + ".jpg")
        if not src.exists():
            src = images_dir / (stem + ".png")
        if not src.exists():
            continue
        if copy_images:
            shutil.copy2(src, out_images / src.name)
        lines = [
            f"{c} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n"
            for c, xc, yc, nw, nh in by_image.get(img_id, [])
        ]
        with open(out_labels / f"{stem}.txt", "w", encoding="utf-8") as lf:
            lf.writelines(lines)
        count += 1
    return count


def parse_voc_xml(xml_path: Path) -> list[tuple[str, int, int, int, int]]:
    """Parse VOC XML; returns list of (class_name, xmin, ymin, xmax, ymax)."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    results = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None:
            continue
        name = (name_el.text or "").strip()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = int(float(bnd.find("xmin").text or 0))
        ymin = int(float(bnd.find("ymin").text or 0))
        xmax = int(float(bnd.find("xmax").text or 0))
        ymax = int(float(bnd.find("ymax").text or 0))
        results.append((name, xmin, ymin, xmax, ymax))
    return results


def get_voc_image_size(xml_path: Path) -> tuple[int, int]:
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    if size is not None:
        w = int(size.find("width").text or 0) or 1
        h = int(size.find("height").text or 0) or 1
        return w, h
    return 1, 1


def convert_voc_dataset(
    annotations_dir: Path,
    images_dir: Path,
    out_images: Path,
    out_labels: Path,
    label_mapping: dict[str, str],
    copy_images: bool = True,
) -> int:
    """
    Convert Pascal VOC XML annotations to YOLO .txt.
    Expects annotations_dir/*.xml and matching images in images_dir.
    """
    count = 0
    for xml_path in annotations_dir.glob("*.xml"):
        stem = xml_path.stem
        img_w, img_h = get_voc_image_size(xml_path)
        boxes = parse_voc_xml(xml_path)
        lines = []
        for name, xmin, ymin, xmax, ymax in boxes:
            unified = normalize_label(name, label_mapping)
            if unified is None:
                continue
            class_id = UNIFIED_CLASSES.index(unified)
            xc, yc, nw, nh = voc_to_yolo_boxes(xmin, ymin, xmax, ymax, img_w, img_h)
            lines.append(f"{class_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")
        out_labels.mkdir(parents=True, exist_ok=True)
        label_path = out_labels / f"{stem}.txt"
        with open(label_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            src = images_dir / f"{stem}{ext}"
            if src.exists():
                if copy_images:
                    shutil.copy2(src, out_images / src.name)
                count += 1
                break
    return count


def main():
    parser = argparse.ArgumentParser(description="Merge PII datasets into YOLO format.")
    parser.add_argument("--config", type=Path, default=Path("config/pii_classes.yaml"), help="PII class config YAML")
    parser.add_argument("--output", type=Path, default=Path("data/merged"), help="Output merged dataset root")
    parser.add_argument("--coco", nargs="*", metavar="JSON:IMAGES_DIR", help="COCO: path/to/annotations.json path/to/images")
    parser.add_argument("--voc", nargs="*", metavar="ANNOTATIONS_DIR:IMAGES_DIR", help="VOC: path/to/annotations path/to/images")
    parser.add_argument("--no-copy-images", action="store_true", help="Do not copy images (only write labels)")
    args = parser.parse_args()

    config_path = args.config
    if not config_path.is_absolute():
        config_path = Path(__file__).resolve().parent.parent / config_path
    out_root = args.output
    if not out_root.is_absolute():
        out_root = Path(__file__).resolve().parent.parent / out_root
    out_images = out_root / "images" / "train"
    out_labels = out_root / "labels" / "train"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    label_mapping = load_label_mapping(config_path)
    copy_images = not args.no_copy_images
    total = 0

    # COCO: --coco json_path images_dir [json2 images2 ...]
    if args.coco:
        i = 0
        while i < len(args.coco) - 1:
            coco_json = Path(args.coco[i])
            images_dir = Path(args.coco[i + 1])
            n = convert_coco_dataset(
                coco_json, images_dir, out_images, out_labels, label_mapping, copy_images
            )
            total += n
            i += 2

    # VOC: --voc ann_dir images_dir [ann_dir2 images_dir2 ...]
    if args.voc:
        i = 0
        while i < len(args.voc) - 1:
            ann_dir = Path(args.voc[i])
            images_dir = Path(args.voc[i + 1])
            n = convert_voc_dataset(
                ann_dir, images_dir, out_images, out_labels, label_mapping, copy_images
            )
            total += n
            i += 2

    # Write dataset.yaml for Ultralytics
    dataset_yaml = out_root / "dataset.yaml"
    dataset_yaml.write_text(
        f"# Merged PII dataset - YOLO format\n"
        f"path: {out_root.resolve()}\n"
        f"train: images/train\n"
        f"val: images/train\n"
        f"names:\n"
        + "\n".join(f"  {i}: {c}" for i, c in enumerate(UNIFIED_CLASSES))
        + "\n",
        encoding="utf-8",
    )
    print(f"Merged dataset written to {out_root}; dataset.yaml created. Approx images: {total}")


if __name__ == "__main__":
    main()
