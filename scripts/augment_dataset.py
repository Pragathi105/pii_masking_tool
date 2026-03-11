"""
Apply Albumentations augmentations to a YOLO-format PII dataset.
Simulates real-world noise: blur, rotation, low light, etc.
Output is written as new images + YOLO .txt labels to an output directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np


def parse_yolo_label(path: Path, img_w: int, img_h: int) -> list[tuple[int, float, float, float, float]]:
    """Read YOLO .txt and return list of (class_id, x_center, y_center, w, h) in pixel coords for Albumentations."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(parts[0])
        xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        # Convert to pixel bbox [x_min, y_min, x_max, y_max] for albumentations
        x_min = (xc - w / 2) * img_w
        y_min = (yc - h / 2) * img_h
        x_max = (xc + w / 2) * img_w
        y_max = (yc + h / 2) * img_h
        out.append((c, x_min, y_min, x_max, y_max))
    return out


def yolo_boxes_from_albumentations(
    bboxes: list[tuple[float, float, float, float]],
    class_ids: list[int],
    new_h: int,
    new_w: int,
) -> list[str]:
    """Convert back to YOLO normalized format (class_id x_center y_center w h)."""
    lines = []
    for (x_min, y_min, x_max, y_max), c in zip(bboxes, class_ids):
        if new_w <= 0 or new_h <= 0:
            continue
        xc = (x_min + x_max) / 2 / new_w
        yc = (y_min + y_max) / 2 / new_h
        w = (x_max - x_min) / new_w
        h = (y_max - y_min) / new_h
        xc = max(0, min(1, xc))
        yc = max(0, min(1, yc))
        w = max(1e-6, min(1, w))
        h = max(1e-6, min(1, h))
        lines.append(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    return lines


def get_augmentation_pipeline() -> A.Compose:
    """Real-world style augmentations: blur, rotation, brightness/contrast, noise."""
    return A.Compose(
        [
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                    A.MotionBlur(blur_limit=5, p=0.2),
                    A.Defocus(radius=(1, 3), alias_blur=(0.1, 0.5), p=0.2),
                ],
                p=0.4,
            ),
            A.Rotate(limit=15, border_mode=cv2.BORDER_REPLICATE, p=0.4),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
            A.GaussNoise(var_limit=(10, 50), p=0.2),
            A.CLAHE(clip_limit=2, tile_grid_size=(8, 8), p=0.2),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]),
    )


def main():
    parser = argparse.ArgumentParser(description="Augment YOLO PII dataset with Albumentations.")
    parser.add_argument("--images", type=Path, required=True, help="Input images directory")
    parser.add_argument("--labels", type=Path, required=True, help="Input labels directory (YOLO .txt)")
    parser.add_argument("--out-images", type=Path, required=True, help="Output images directory")
    parser.add_argument("--out-labels", type=Path, required=True, help="Output labels directory")
    parser.add_argument("--factor", type=int, default=2, help="Number of augmented copies per image (default 2)")
    args = parser.parse_args()

    transform = get_augmentation_pipeline()
    args.out_images.mkdir(parents=True, exist_ok=True)
    args.out_labels.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = [f for f in args.images.iterdir() if f.suffix.lower() in exts]
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        label_path = args.labels / f"{img_path.stem}.txt"
        boxes_and_classes = parse_yolo_label(label_path, w, h)
        bboxes = [(x_min, y_min, x_max, y_max) for (_, x_min, y_min, x_max, y_max) in boxes_and_classes]
        class_labels = [c for (c, *_) in boxes_and_classes]

        for i in range(args.factor):
            try:
                transformed = transform(image=img, bboxes=bboxes, class_labels=class_labels)
            except Exception:
                transformed = {"image": img, "bboxes": bboxes, "class_labels": class_labels}
            out_img = transformed["image"]
            out_h, out_w = out_img.shape[:2]
            lines = yolo_boxes_from_albumentations(
                transformed["bboxes"], transformed["class_labels"], out_h, out_w
            )
            out_name = f"{img_path.stem}_aug{i}{img_path.suffix}"
            out_img_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(args.out_images / out_name), out_img_bgr)
            (args.out_labels / f"{img_path.stem}_aug{i}.txt").write_text("".join(lines), encoding="utf-8")
    print(f"Augmented {len(image_files)} images x {args.factor} -> {args.out_images}")


if __name__ == "__main__":
    main()
