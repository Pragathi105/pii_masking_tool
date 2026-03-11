# PII Masking GUI

Desktop app: upload an image → detect PII → blur sensitive regions → save.

## Run

From the **project root** (the folder that contains `gui/` and `scripts/`):

```bash
python run_gui.py
```

Or:

```bash
python gui/pii_mask_app.py
```

## Requirements

- Trained model at `runs/pii_detect/train/weights/best.pt`  
  If missing, train first: `python scripts/train.py --data data/synthetic/dataset.yaml`
- Python packages from project `requirements.txt` (OpenCV, Pillow, Ultralytics, etc.)

## Usage

1. **Upload image** – open a file (PNG, JPG, etc.) that may contain PII.
2. **Detect & blur PII** – run the model and blur detected regions in the image.
3. **Save anonymized** – save the blurred image to a new file.

No extra dependencies; uses Tkinter (included with Python).
