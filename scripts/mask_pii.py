"""
PII Masking Tool: run YOLO detection and apply Gaussian blur or solid black fill
to bounding box regions. Processes a directory of images and saves anonymized
versions to an output folder.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def xyxy_to_ints(box: list[float] | np.ndarray) -> tuple[int, int, int, int]:
    """Convert [x1, y1, x2, y2] to ints and clamp to image bounds."""
    x1, y1, x2, y2 = map(int, (box[0], box[1], box[2], box[3]))
    return x1, y1, x2, y2


def apply_gaussian_blur(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, ksize: int = 31) -> None:
    """Blur the region [x1,y1,x2,y2] in-place. ksize must be odd."""
    if ksize % 2 == 0:
        ksize += 1
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    blurred = cv2.GaussianBlur(roi, (ksize, ksize), 0)
    img[y1:y2, x1:x2] = blurred


def apply_black_fill(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    """Fill the region [x1,y1,x2,y2] with black in-place."""
    img[y1:y2, x1:x2] = 0


def clamp_boxes_to_image(boxes: np.ndarray, height: int, width: int) -> np.ndarray:
    """Clamp box coordinates to image dimensions."""
    out = boxes.copy()
    out[:, 0] = np.clip(out[:, 0], 0, width - 1)   # x1
    out[:, 1] = np.clip(out[:, 1], 0, height - 1)   # y1
    out[:, 2] = np.clip(out[:, 2], 0, width - 1)    # x2
    out[:, 3] = np.clip(out[:, 3], 0, height - 1)   # y2
    return out


def mask_image(
    img: np.ndarray,
    boxes: np.ndarray,
    mode: str = "blur",
    blur_ksize: int = 31,
) -> np.ndarray:
    """
    Apply masking to image at given boxes (xyxy format, pixel coords).
    mode: 'blur' (Gaussian) or 'black'.
    """
    img = img.copy()
    h, w = img.shape[:2]
    boxes = clamp_boxes_to_image(boxes, h, w)
    for i in range(len(boxes)):
        x1, y1, x2, y2 = xyxy_to_ints(boxes[i])
        if x2 <= x1 or y2 <= y1:
            continue
        if mode == "black":
            apply_black_fill(img, x1, y1, x2, y2)
        else:
            apply_gaussian_blur(img, x1, y1, x2, y2, ksize=blur_ksize)
    return img


def process_directory(
    model,
    input_dir: Path,
    output_dir: Path,
    mode: str = "blur",
    blur_ksize: int = 31,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    exts: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
) -> int:
    """
    Run detection on all images in input_dir, mask PII, and save to output_dir.
    Returns number of images processed.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    image_files = [f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in exts]
    count = 0
    for path in image_files:
        img = cv2.imread(str(path))
        if img is None:
            continue
        results = model.predict(
            path,
            conf=conf_thres,
            iou=iou_thres,
            verbose=False,
        )
        if not results:
            cv2.imwrite(str(output_dir / path.name), img)
            count += 1
            continue
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            cv2.imwrite(str(output_dir / path.name), img)
            count += 1
            continue
        boxes_xyxy = r.boxes.xyxy.cpu().numpy()
        masked = mask_image(img, boxes_xyxy, mode=mode, blur_ksize=blur_ksize)
        out_path = output_dir / path.name
        cv2.imwrite(str(out_path), masked)
        count += 1
    return count


def _project_root() -> Path:
    """Project root (parent of scripts/)."""
    return Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Mask PII in images using YOLO detections.")
    parser.add_argument("--model", type=str, required=True, help="Path to trained .pt weights or YOLO model")
    parser.add_argument("--input", type=Path, required=True, help="Directory of images to process")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for anonymized images")
    parser.add_argument("--mode", choices=("blur", "black"), default="blur", help="Mask style: blur or black fill")
    parser.add_argument("--blur-ksize", type=int, default=31, help="Gaussian blur kernel size (odd)")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    args = parser.parse_args()

    root = _project_root()
    # Resolve relative paths from project root
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = root / model_path
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Train first: python scripts/train.py --data data/synthetic/dataset.yaml"
        )
    input_dir = Path(args.input)
    if not input_dir.is_absolute():
        input_dir = root / input_dir
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}\n"
            "If you have no merged data, use: --input data/synthetic/images/train"
        )
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    n = process_directory(
        model,
        input_dir,
        output_dir,
        mode=args.mode,
        blur_ksize=args.blur_ksize,
        conf_thres=args.conf,
        iou_thres=args.iou,
    )
    print(f"Anonymized {n} images -> {output_dir}")


if __name__ == "__main__":
    main()
