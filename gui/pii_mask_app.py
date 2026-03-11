"""
PII Masking GUI: upload an image, run detection, blur sensitive regions, and save.
Run from project root: python gui/pii_mask_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, ImageTk

# Import masking logic (works when run from project root or from gui/)
sys.path.insert(0, str(ROOT / "scripts"))
from mask_pii import mask_image

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except ImportError:
    import Tkinter as tk
    import ttk
    import tkFileDialog as filedialog
    import tkMessageBox as messagebox


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_model():
    """Load YOLO model; weights path relative to project root."""
    from ultralytics import YOLO
    model_path = ROOT / "runs" / "pii_detect" / "train" / "weights" / "best.pt"
    if not model_path.exists():
        return None, f"Model not found at:\n{model_path}\n\nTrain first:\npython scripts/train.py --data data/synthetic/dataset.yaml"
    return YOLO(str(model_path)), None


def detect_and_mask(model, img_bgr: np.ndarray, conf: float = 0.25, blur_ksize: int = 31) -> np.ndarray:
    """Run detection and blur PII regions. img_bgr is BGR (OpenCV). Returns BGR image."""
    results = model.predict(img_bgr, conf=conf, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return img_bgr.copy()
    boxes = results[0].boxes.xyxy.cpu().numpy()
    return mask_image(img_bgr, boxes, mode="blur", blur_ksize=blur_ksize)


def load_image_cv2(path: Path) -> np.ndarray | None:
    """Load image with OpenCV. Uses bytes + imdecode so Unicode paths work on Windows."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def save_image_cv2(path: Path, img_bgr: np.ndarray) -> bool:
    """Save image. Uses imencode + file write so Unicode paths work on Windows."""
    try:
        ext = path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            _, buf = cv2.imencode(".jpg", img_bgr)
        else:
            _, buf = cv2.imencode(".png", img_bgr)
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        return True
    except Exception:
        return False


def cv2_to_photoimage(img_bgr: np.ndarray, max_size: tuple[int, int] = (900, 600)) -> ImageTk.PhotoImage:
    """Convert BGR OpenCV image to a Tkinter PhotoImage, scaled to fit max_size."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    pil.thumbnail(max_size, Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(pil)


class PIIMaskApp:
    def __init__(self):
        self.win = tk.Tk()
        self.win.title("PII Masking – Upload, Detect & Blur")
        self.win.minsize(700, 500)
        self.win.geometry("900x650")

        self.model = None
        self.model_error = None
        self.current_path: Path | None = None
        self.current_img_bgr: np.ndarray | None = None  # original BGR
        self.masked_img_bgr: np.ndarray | None = None   # after blur
        self._photo_ref = None  # keep reference so image shows

        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.win, padding=10)
        top.pack(fill=tk.X)

        ttk.Button(top, text="Upload image", command=self._open_file).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Detect & blur PII", command=self._detect_and_blur).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Save anonymized", command=self._save).pack(side=tk.LEFT, padx=4)

        ttk.Label(top, text="Confidence:").pack(side=tk.LEFT, padx=(12, 2))
        self.conf_var = tk.IntVar(value=15)  # 5–50 means 0.05–0.50
        conf_scale = ttk.Scale(top, from_=5, to=50, variable=self.conf_var, length=120, orient=tk.HORIZONTAL)
        conf_scale.pack(side=tk.LEFT, padx=2)
        self.conf_label = ttk.Label(top, text="0.15")
        self.conf_label.pack(side=tk.LEFT, padx=2)

        def _update_conf_label(*args):
            try:
                v = self.conf_var.get()
                self.conf_label.config(text=f"{v / 100:.2f}")
            except (ValueError, tk.TclError):
                pass

        self.conf_var.trace_add("write", _update_conf_label)
        ttk.Label(top, text="(lower = more detections)").pack(side=tk.LEFT, padx=4)

        ttk.Separator(self.win, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        self.status = ttk.Label(
            self.win,
            text="Upload an image → Detect & blur. If nothing is detected on new documents, lower the confidence.",
            relief=tk.SUNKEN, anchor=tk.W,
        )
        self.status.pack(fill=tk.X, padx=10, pady=4)

        canvas_frame = ttk.Frame(self.win, padding=10)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(canvas_frame, bg="#2b2b2b", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

    def _on_canvas_resize(self, event=None):
        """Redraw current image when canvas is resized."""
        if self.masked_img_bgr is not None:
            self._show_image(self.masked_img_bgr)
        elif self.current_img_bgr is not None:
            self._show_image(self.current_img_bgr)

    def _open_file(self):
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.current_path = Path(path)
        img = load_image_cv2(self.current_path)
        if img is None:
            messagebox.showerror("Error", "Could not load image. Check that the file is a valid image (PNG, JPG, etc.).")
            return
        self.current_img_bgr = img
        self.masked_img_bgr = None
        self._show_image(img)
        self.status.config(text=f"Loaded: {self.current_path.name}")

    def _show_image(self, img_bgr: np.ndarray):
        cw = self.canvas.winfo_width() or 800
        ch = self.canvas.winfo_height() or 500
        max_size = (max(400, cw - 20), max(300, ch - 20))
        self._photo_ref = cv2_to_photoimage(img_bgr, max_size=max_size)
        self.canvas.delete("all")
        iw = self._photo_ref.width()
        ih = self._photo_ref.height()
        x = max(0, (cw - iw) // 2)
        y = max(0, (ch - ih) // 2)
        self.canvas.create_image(x, y, anchor=tk.NW, image=self._photo_ref)

    def _get_conf(self) -> float:
        try:
            v = self.conf_var.get()  # 5–50
            return max(0.05, min(0.50, v / 100.0))
        except (ValueError, AttributeError, tk.TclError):
            return 0.15

    def _detect_and_blur(self):
        if self.current_img_bgr is None:
            messagebox.showinfo("Info", "Upload an image first.")
            return
        if self.model is None:
            self.model, err = load_model()
            if err:
                messagebox.showerror("Model not found", err)
                return
        conf = self._get_conf()
        try:
            masked = detect_and_mask(self.model, self.current_img_bgr, conf=conf)
            self.masked_img_bgr = masked
            self._show_image(masked)
            self.status.config(text=f"PII regions blurred (conf={conf}). You can save the result.")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.status.config(text="Detection failed.")

    def _save(self):
        if self.masked_img_bgr is None:
            messagebox.showinfo("Info", "Run 'Detect & blur PII' first, then save.")
            return
        default_name = "anonymized.png"
        if self.current_path:
            default_name = self.current_path.stem + "_anonymized.png"
        path = filedialog.asksaveasfilename(
            title="Save anonymized image",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All files", "*.*")],
        )
        if path:
            ok = save_image_cv2(Path(path), self.masked_img_bgr)
            if ok:
                self.status.config(text=f"Saved: {path}")
                messagebox.showinfo("Saved", f"Saved to\n{path}")
            else:
                messagebox.showerror("Error", "Could not save file. Try a path without special characters.")

    def run(self):
        self.win.mainloop()


def main():
    app = PIIMaskApp()
    app.run()


if __name__ == "__main__":
    main()
