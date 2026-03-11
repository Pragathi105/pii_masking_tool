"""
Download and prepare a PII/document dataset for training.
Sources:
  - synthetic: Generate data locally (no download). Same as running generate_synthetic_pii.py.
  - huggingface: Download FUNSD from Hugging Face and convert to YOLO (NAME, DATE, SSN, ADDRESS).
  - kaggle: Download a dataset via Kaggle API (requires kaggle.json). Example: toshihikochen/doclaynet-v1-2-yolo
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Unified classes for our model
CLASSES = ["NAME", "DATE", "SSN", "ADDRESS"]
# FUNSD entity types -> our class index (HEADER->DATE, QUESTION->ADDRESS, ANSWER->NAME, OTHER->SSN for variety)
FUNSD_TO_CLASS = {"header": 1, "question": 3, "answer": 0, "other": 2}


def run_synthetic(output: Path, count: int) -> None:
    """Generate synthetic dataset locally."""
    root = Path(__file__).resolve().parent.parent
    script = root / "scripts" / "generate_synthetic_pii.py"
    subprocess.run(
        [sys.executable, str(script), "--output", str(output), "--count", str(count)],
        check=True,
        cwd=str(root),
    )


def download_huggingface_funsd(output: Path) -> None:
    """Download FUNSD from Hugging Face and convert to YOLO format."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("Install Hugging Face datasets: pip install datasets")
        raise

    print("Loading FUNSD from Hugging Face...")
    ds = load_dataset("nielsr/funsd", trust_remote_code=True)
    # FUNSD columns: id, words, bboxes (in 0-1000 scale), ner_tags, image
    img_dir_train = output / "images" / "train"
    label_dir_train = output / "labels" / "train"
    img_dir_val = output / "images" / "val"
    label_dir_val = output / "labels" / "val"
    img_dir_train.mkdir(parents=True, exist_ok=True)
    label_dir_train.mkdir(parents=True, exist_ok=True)
    img_dir_val.mkdir(parents=True, exist_ok=True)
    label_dir_val.mkdir(parents=True, exist_ok=True)

    for split in ("train", "test"):
        img_dir = img_dir_val if split == "test" else img_dir_train
        label_dir = label_dir_val if split == "test" else label_dir_train
        try:
            part = ds[split]
        except KeyError:
            part = ds["train"]
        # Get id2label from features if available
        id2label = getattr(part.features.get("ner_tags"), "feature", None)
        if id2label is not None and hasattr(id2label, "names"):
            id2label = id2label.names
        else:
            id2label = ["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER", "B-OTHER", "I-OTHER"]
        for idx, ex in enumerate(part):
            image = ex.get("image")
            if image is None:
                continue
            try:
                if hasattr(image, "save"):
                    img_path = img_dir / f"funsd_{split}_{idx}.png"
                    image.save(img_path)
                    w, h = image.size
                else:
                    import numpy as np
                    from PIL import Image
                    arr = np.array(image)
                    img_path = img_dir / f"funsd_{split}_{idx}.png"
                    Image.fromarray(arr).save(img_path)
                    h, w = arr.shape[:2]
            except Exception as e:
                print(f"Skipping {split}/{idx}: {e}")
                continue
            bboxes = ex.get("bboxes") or ex.get("boxes") or []
            ner_tags = ex.get("ner_tags") or []
            if len(bboxes) != len(ner_tags):
                ner_tags = [0] * len(bboxes)
            lines = []
            # FUNSD bboxes are in 0-1000 normalized scale
            for box, tag_id in zip(bboxes, ner_tags):
                if len(box) != 4:
                    continue
                x0, y0, x1, y1 = box[0] / 1000.0, box[1] / 1000.0, box[2] / 1000.0, box[3] / 1000.0
                xc = (x0 + x1) / 2
                yc = (y0 + y1) / 2
                bw = max(1e-6, x1 - x0)
                bh = max(1e-6, y1 - y0)
                label_str = id2label[tag_id] if isinstance(tag_id, int) and tag_id < len(id2label) else "O"
                # B-HEADER -> header, I-HEADER -> header, etc.
                label_lower = label_str.replace("B-", "").replace("I-", "").lower()
                cid = FUNSD_TO_CLASS.get(label_lower, 2)
                xc = max(0, min(1, xc))
                yc = max(0, min(1, yc))
                bw = max(1e-6, min(1, bw))
                bh = max(1e-6, min(1, bh))
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            stem = img_path.stem
            (label_dir / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n" + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES)) + "\n",
        encoding="utf-8",
    )
    print(f"FUNSD converted to YOLO format -> {output}")


def download_kaggle(dataset: str, output: Path) -> None:
    """Download a Kaggle dataset (e.g. toshihikochen/doclaynet-v1-2-yolo). Requires kaggle.json."""
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset, "-p", str(output), "--unzip"],
        check=True,
    )
    print(f"Downloaded {dataset} -> {output}. You may need to point --data to a dataset.yaml inside.")


def main():
    parser = argparse.ArgumentParser(description="Download or generate PII dataset.")
    parser.add_argument("--source", choices=("synthetic", "huggingface", "kaggle"), default="synthetic")
    parser.add_argument("--output", type=Path, default=Path("data/dataset"))
    parser.add_argument("--count", type=int, default=500, help="For synthetic: number of images")
    parser.add_argument("--dataset", type=str, help="For kaggle: dataset slug, e.g. toshihikochen/doclaynet-v1-2-yolo")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out = args.output if args.output.is_absolute() else root / args.output

    if args.source == "synthetic":
        run_synthetic(out, args.count)
    elif args.source == "huggingface":
        download_huggingface_funsd(out)
    elif args.source == "kaggle":
        if not args.dataset:
            print("For --source kaggle provide --dataset e.g. toshihikochen/doclaynet-v1-2-yolo")
            sys.exit(1)
        download_kaggle(args.dataset, out)


if __name__ == "__main__":
    main()
