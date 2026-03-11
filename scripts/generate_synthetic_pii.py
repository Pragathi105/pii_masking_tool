"""
Generate a synthetic PII dataset: document-style images with NAME, DATE, SSN, ADDRESS
regions and YOLO-format labels. No external data required.
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Class order: NAME=0, DATE=1, SSN=2, ADDRESS=3
CLASSES = ["NAME", "DATE", "SSN", "ADDRESS"]


def get_font(size: int, root: Path) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try system fonts (Windows Fonts, project, or generic name), fallback to default."""
    import sys
    search_dirs = []
    if sys.platform == "win32":
        search_dirs.append(Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts")
    search_dirs.append(root)
    for d in search_dirs:
        if not d.exists():
            continue
        for name in ("arial.ttf", "Arial.ttf", "ariali.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
            path = d / name
            if path.exists():
                try:
                    return ImageFont.truetype(str(path), size)
                except OSError:
                    pass
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def random_name() -> str:
    first = random.choice(["John", "Jane", "Alex", "Maria", "David", "Sarah", "Michael", "Emily"])
    last = random.choice(["Smith", "Doe", "Johnson", "Williams", "Brown", "Davis", "Miller"])
    return f"{first} {last}"


def random_date() -> str:
    m, d, y = random.randint(1, 12), random.randint(1, 28), random.randint(1980, 2010)
    return f"{m:02d}/{d:02d}/{y}"


def random_ssn() -> str:
    a, b, c = random.randint(100, 999), random.randint(10, 99), random.randint(1000, 9999)
    return f"{a}-{b}-{c}"


def random_address() -> str:
    num = random.randint(1, 9999)
    street = random.choice(["Main St", "Oak Ave", "Maple Dr", "Cedar Ln", "Elm St", "Park Ave"])
    city = random.choice(["Boston", "Austin", "Seattle", "Denver", "Chicago", "Miami"])
    state = random.choice(["MA", "TX", "WA", "CO", "IL", "FL"])
    zip_code = random.randint(10000, 99999)
    return f"{num} {street}, {city}, {state} {zip_code}"


def _draw_field(
    draw: ImageDraw.ImageDraw,
    padding: int,
    y: int,
    label: str,
    value: str,
    class_id: int,
    img_w: int,
    img_h: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    boxes: list,
) -> int:
    """Draw one label+value row; return next y."""
    draw.text((padding, y), label + " ", fill=(80, 80, 80), font=font_small)
    try:
        lw, lh = draw.textbbox((0, 0), label + " ", font=font_small)[2:4]
    except AttributeError:
        lw, lh = draw.textsize(label + " ", font=font_small)
    x_val = padding + lw
    draw.text((x_val, y), value, fill=(20, 20, 20), font=font)
    try:
        bx0, by0, bx1, by1 = draw.textbbox((x_val, y), value, font=font)
    except AttributeError:
        vw, vh = draw.textsize(value, font=font)
        bx0, by0, bx1, by1 = x_val, y, x_val + vw, y + vh
    x1, y1 = max(0, bx0 - 2), max(0, by0 - 2)
    x2, y2 = min(img_w, bx1 + 2), min(img_h, by1 + 2)
    boxes.append((class_id, (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h))
    return y + (y2 - y1) + 6


def draw_document(
    img_w: int = 640,
    img_h: int = 480,
    font_size: int = 18,
    padding: int = 40,
    root: Path | None = None,
    layout: str = "form",
) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]:
    """
    Draw a document with PII. layout: 'form' (default), 'card' (compact), 'receipt' (narrow).
    Returns (PIL Image, list of (class_id, xc, yc, w, h) normalized).
    """
    root = root or Path(__file__).resolve().parent.parent
    # Slight background variation so model doesn't overfit to one color
    bg = (248, 248, 252)
    if random.random() < 0.3:
        bg = (240, 242, 245)
    elif random.random() < 0.5:
        bg = (252, 250, 248)
    img = Image.new("RGB", (img_w, img_h), color=bg)
    draw = ImageDraw.Draw(img)
    font = get_font(font_size, root)
    font_small = get_font(max(10, font_size - 4), root)
    line_height = int(font_size * 2.2)
    boxes: list[tuple[int, float, float, float, float]] = []
    y = padding

    if layout == "card":
        # Compact card style: label and value on same line, smaller
        headers = ["Name", "DOB", "SSN", "Address"]
        values = [random_name(), random_date(), random_ssn(), random_address()]
        for i, (h, v) in enumerate(zip(headers, values)):
            row = f"{h}: {v}"
            draw.text((padding, y), row, fill=(30, 30, 30), font=font_small)
            try:
                bx0, by0, bx1, by1 = draw.textbbox((padding, y), row, font=font_small)
            except AttributeError:
                bw, bh = draw.textsize(row, font=font_small)
                bx0, by0, bx1, by1 = padding, y, padding + bw, y + bh
            x1 = max(0, bx0 - 2)
            y1 = max(0, by0 - 2)
            x2 = min(img_w, bx1 + 2)
            y2 = min(img_h, by1 + 2)
            # Annotate only the value part (approximate: second half of line)
            val_start = (bx0 + bx1) // 2
            boxes.append((i, (val_start + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, (x2 - val_start) / img_w, (y2 - y1) / img_h))
            y += line_height
        return img, boxes

    if layout == "receipt":
        # Narrow receipt: one column, small font
        y = _draw_field(draw, padding, y, "Name", random_name(), 0, img_w, img_h, font_small, font_small, boxes)
        y = _draw_field(draw, padding, y, "Date", random_date(), 1, img_w, img_h, font_small, font_small, boxes)
        y = _draw_field(draw, padding, y, "SSN", random_ssn(), 2, img_w, img_h, font_small, font_small, boxes)
        y = _draw_field(draw, padding, y, "Addr", random_address(), 3, img_w, img_h, font_small, font_small, boxes)
        return img, boxes

    # Default: form layout
    draw.text((padding, y), "Sample Document / Form", fill=(60, 60, 60), font=font)
    y += line_height + 10
    y = _draw_field(draw, padding, y, "Name:", random_name(), 0, img_w, img_h, font, font_small, boxes)
    y = _draw_field(draw, padding, y, "Date of Birth:", random_date(), 1, img_w, img_h, font, font_small, boxes)
    y = _draw_field(draw, padding, y, "SSN:", random_ssn(), 2, img_w, img_h, font, font_small, boxes)
    y = _draw_field(draw, padding, y, "Address:", random_address(), 3, img_w, img_h, font, font_small, boxes)
    return img, boxes


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic PII dataset (YOLO format).")
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"), help="Output dataset root")
    parser.add_argument("--count", type=int, default=500, help="Number of images to generate")
    parser.add_argument("--img-size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    out = args.output if args.output.is_absolute() else root / args.output
    img_dir = out / "images" / "train"
    label_dir = out / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    w, h = args.img_size[0], args.img_size[1]
    layouts = ["form", "form", "card", "receipt"]  # form more common
    for i in range(args.count):
        # Vary size and style so model generalizes to new-looking images
        img_w = w + random.randint(-80, 80) if args.count > 1 else w
        img_h = h + random.randint(-60, 60) if args.count > 1 else h
        img_w = max(320, min(800, img_w))
        img_h = max(240, min(600, img_h))
        font_size = random.randint(14, 22)
        padding = random.randint(30, 50)
        layout = random.choice(layouts)
        img, boxes = draw_document(img_w=img_w, img_h=img_h, font_size=font_size, padding=padding, root=root, layout=layout)
        name = f"doc_{i:05d}"
        img.save(img_dir / f"{name}.png")
        with open(label_dir / f"{name}.txt", "w", encoding="utf-8") as f:
            for cid, xc, yc, bw, bh in boxes:
                f.write(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    (out / "dataset.yaml").write_text(
        f"# Synthetic PII dataset\n"
        f"path: {out.resolve()}\n"
        f"train: images/train\n"
        f"val: images/train\n"
        f"names:\n" + "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES)) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {args.count} images -> data/synthetic")
    print("Run: python scripts/train.py --data data/synthetic/dataset.yaml")


if __name__ == "__main__":
    main()
