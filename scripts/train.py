"""
Train the PII detection model (YOLO with dropout in head) on the merged dataset.
Uses Ultralytics training loop; optional Albumentations-augmented data can be
merged beforehand and pointed to via --data.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train PII YOLO model with dropout.")
    parser.add_argument("--model", type=str, default="config/yolo_pii.yaml", help="Custom PII YAML (with dropout) or base .pt (e.g. yolo11n.pt)")
    parser.add_argument("--data", type=Path, default=Path("data/merged/dataset.yaml"), help="Dataset YAML path")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--project", type=str, default="runs/pii_detect")
    parser.add_argument("--name", type=str, default="train")
    parser.add_argument("--dropout", type=float, default=0.0, help="Extra dropout (model YAML already has 0.1 in head)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_path = args.data if args.data.is_absolute() else root / args.data
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}. Run merge_datasets.py first.")

    # Resolve model path: custom PII YAML (with dropout in head) or pretrained .pt
    model_arg = args.model
    if model_arg.endswith(".yaml") and not Path(model_arg).is_absolute():
        model_arg = str(root / model_arg)
    if "yolo_pii" in model_arg and not Path(model_arg).exists():
        model_arg = str(root / "config" / "yolo_pii.yaml")

    from ultralytics import YOLO

    model = YOLO(model_arg)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=(model_arg.endswith(".pt")),
    )
    print(f"Training complete. Best weights and logs in {args.project}/{args.name}")


if __name__ == "__main__":
    main()
