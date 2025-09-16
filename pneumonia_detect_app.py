import os, sys, threading
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image

# ---- TensorFlow ----
try:
    import tensorflow as tf
except Exception as e:
    import tkinter as tk
    from tkinter import messagebox
    tk.Tk().withdraw()
    messagebox.showerror("TensorFlow Hatası",
        f"TensorFlow import edilemedi:\n{e}\n\nÇözüm:\n  pip install tensorflow==2.20.0")
    sys.exit(1)

# ---- CustomTkinter UI ----
import customtkinter as ctk
from tkinter import filedialog, messagebox

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

APP_TITLE = "Pnömoni Tespit Sistemi — Metehan DOĞAN"
DEFAULT_IMG_SIZE = 150
DEFAULT_CHANNELS = 1
THRESHOLD = 0.5
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def infer_input_specs(model) -> tuple[int, int]:

    try:
        shape = model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        if len(shape) == 4:
            h, w, c = shape[1], shape[2], shape[3]
            if h is not None and w is not None and c is not None:
                return int(h), int(c)
    except Exception:
        pass
    return DEFAULT_IMG_SIZE, DEFAULT_CHANNELS

def preprocess(pil_img: Image.Image, img_size: int, channels: int) -> np.ndarray:
    """
    channels=1: grayscale -> (1, H, W, 1)
    channels=3: RGB       -> (1, H, W, 3)
    """
    if channels == 1:
        img = pil_img.convert("L").resize((img_size, img_size))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=(0, -1))
    else:
        img = pil_img.convert("RGB").resize((img_size, img_size))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)
    return arr

def list_images(folder: Path) -> List[Path]:
    out = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            out.append(p)
    return out

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1100x700")
        self.minsize(960, 640)

        # state
        self.model = None
        self.model_path = None
        self.img_size = DEFAULT_IMG_SIZE
        self.channels = DEFAULT_CHANNELS
        self.preview_imgtk = None

        # layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, corner_radius=0, width=260)
        self.sidebar.grid(row=0, column=0, sticky="nsw")
        self.sidebar.grid_rowconfigure(10, weight=1)

        ctk.CTkLabel(self.sidebar, text="Model", font=ctk.CTkFont(size=16, weight="bold")).grid(
            row=0, column=0, padx=16, pady=(16, 8), sticky="w"
        )
        self.model_label = ctk.CTkLabel(self.sidebar, text="(yüklenmedi)", wraplength=220)
        self.model_label.grid(row=1, column=0, padx=16, sticky="w")

        self.btn_load_model = ctk.CTkButton(self.sidebar, text="Model Seç (.h5/.keras)", command=self.on_select_model)
        self.btn_load_model.grid(row=2, column=0, padx=16, pady=(10, 6), sticky="we")

        sep1 = ctk.CTkFrame(self.sidebar, height=1, fg_color=("gray70", "gray25"))
        sep1.grid(row=3, column=0, padx=12, pady=12, sticky="we")

        self.btn_open_image = ctk.CTkButton(self.sidebar, text="Tek Görsel Seç", command=self.on_open_image)
        self.btn_open_image.grid(row=4, column=0, padx=16, pady=6, sticky="we")
        self.btn_batch_folder = ctk.CTkButton(self.sidebar, text="Klasörü Tara (Batch)", command=self.on_batch_folder)
        self.btn_batch_folder.grid(row=5, column=0, padx=16, pady=6, sticky="we")

        self.batch_info = ctk.CTkLabel(
            self.sidebar,
            text="Not: test klasöründe önce NORMAL/, sonra PNEUMONIA/ sırayla yazılır.",
            wraplength=220, justify="left"
        )
        self.batch_info.grid(row=6, column=0, padx=16, pady=(4,12), sticky="w")

        # Main area
        self.main = ctk.CTkFrame(self, corner_radius=0)
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.grid_rowconfigure(0, weight=1)
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(1, weight=0)

        self.preview = ctk.CTkLabel(self.main, text="Görsel seçilmedi", anchor="center")
        self.preview.grid(row=0, column=0, padx=12, pady=12, sticky="nsew")

        self.result_card = ctk.CTkFrame(self.main, height=120)
        self.result_card.grid(row=1, column=0, padx=12, pady=(0,12), sticky="we")
        self.result_card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(self.result_card, text="Sonuç", font=ctk.CTkFont(size=16, weight="bold")).grid(
            row=0, column=0, padx=14, pady=(10,0), sticky="w"
        )
        self.result_label = ctk.CTkLabel(self.result_card, text="-", font=ctk.CTkFont(size=22, weight="bold"))
        self.result_label.grid(row=1, column=0, padx=14, pady=(6,4), sticky="w")

        self.pb = ctk.CTkProgressBar(self.result_card, height=12)
        self.pb.grid(row=1, column=1, padx=14, pady=(6,4), sticky="we")
        self.pb.set(0.0)
        self.detail_label = ctk.CTkLabel(self.result_card, text="Detay: -", anchor="w", justify="left")
        self.detail_label.grid(row=2, column=0, columnspan=2, padx=14, pady=(0,12), sticky="we")

        # kısayollar
        self.bind("<Control-o>", lambda e: self.on_open_image())
        self.bind("<Control-m>", lambda e: self.on_select_model())

        # otomatik best.h5 yükle
        self.try_load_default_model()

    # ---------- Model ----------
    def try_load_default_model(self):
        here = Path(__file__).resolve().parent
        p = here / "best.h5"
        if p.exists():
            try:
                self.model = tf.keras.models.load_model(str(p), compile=False)
                self.model_path = str(p)
                self.img_size, self.channels = infer_input_specs(self.model)
                self.model_label.configure(
                    text=f"{p.name}\nIMG_SIZE={self.img_size} | Channels={self.channels}\nEşik={THRESHOLD}",
                    text_color="#7CFC00"
                )
            except Exception as e:
                self.model_label.configure(text=f"(yüklenemedi) {p.name}: {e}", text_color="#ff6b6b")
        else:
            self.model_label.configure(text="(yüklenmedi) — 'Model Seç' ile .h5/.keras seçin", text_color="#ffb84d")

    def on_select_model(self):
        path = filedialog.askopenfilename(
            title="Model seç (.h5 / .keras)",
            filetypes=[("Keras Model", "*.h5;*.keras"), ("Tümü", "*.*")]
        )
        if not path:
            return
        try:
            m = tf.keras.models.load_model(path, compile=False)
            self.model = m
            self.model_path = path
            self.img_size, self.channels = infer_input_specs(self.model)
            self.model_label.configure(
                text=f"{Path(path).name}\nIMG_SIZE={self.img_size} | Channels={self.channels}\nEşik={THRESHOLD}",
                text_color="#7CFC00"
            )
        except Exception as e:
            messagebox.showerror("Model Hatası", f"Model yüklenemedi:\n{e}")

    # ---------- Yardımcılar ----------
    def set_preview(self, pil: Image.Image):
        w = max(600, self.preview.winfo_width() or 600)
        h = max(360, self.preview.winfo_height() or 360)
        img = pil.copy()
        img.thumbnail((w, h))
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.preview_imgtk = ctk_img
        self.preview.configure(image=ctk_img, text="")

    def predict_pil(self, pil: Image.Image):
        if self.model is None:
            raise RuntimeError("Önce bir model yükleyin.")
        x = preprocess(pil, self.img_size, self.channels)
        prob_normal = float(self.model.predict(x, verbose=0)[0][0])  # sigmoid ≈ P(NORMAL)
        is_normal = prob_normal >= THRESHOLD
        label = "Normal (Değil)" if is_normal else "Pnömoni (Hasta)"
        confidence = prob_normal if is_normal else (1.0 - prob_normal)
        return label, confidence, prob_normal

    # ---------- Tek görsel ----------
    def on_open_image(self):
        path = filedialog.askopenfilename(
            title="Görsel seç",
            filetypes=[("Görüntü", "*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff"), ("Tümü", "*.*")]
        )
        if not path:
            return
        try:
            pil = Image.open(path)
        except Exception as e:
            messagebox.showerror("Görsel Hatası", f"Açılamadı:\n{e}")
            return

        try:
            label, conf, p_normal = self.predict_pil(pil)
        except Exception as e:
            messagebox.showerror("Tahmin Hatası", str(e))
            return

        self.set_preview(pil)
        self.result_label.configure(text=label, text_color=("#7CFC00" if "Normal" in label else "#ff6b6b"))
        self.pb.set(p_normal)  # bar: Normal olasılığı
        self.detail_label.configure(
            text=f"Normal olasılığı: {p_normal:.2%}   |   Güven: {conf:.2%}\n"
                 f"IMG_SIZE={self.img_size}   Channels={self.channels}   Eşik={THRESHOLD}"
        )

    # ---------- Batch ----------
    def on_batch_folder(self):
        folder = filedialog.askdirectory(title="Tarama klasörü (örn: chest_xray/test)")
        if not folder:
            return
        folder_path = Path(folder)

        # NORMAL/ ve PNEUMONIA/ varsa bu sırayla; yoksa tüm görüntüler alfabetik
        candidates = []
        normal_dir = folder_path / "NORMAL"
        pneu_dir = folder_path / "PNEUMONIA"
        if normal_dir.exists() and pneu_dir.exists():
            candidates.extend(list_images(normal_dir))
            candidates.extend(list_images(pneu_dir))
        else:
            candidates.extend(list_images(folder_path))

        if not candidates:
            messagebox.showinfo("Bilgi", "Bu klasörde desteklenen görüntü bulunamadı.")
            return

        out_path = folder_path / "predictions_test.txt"
        self.disable_actions(True)
        threading.Thread(target=self._batch_worker, args=(candidates, out_path), daemon=True).start()

    def _batch_worker(self, files: List[Path], out_path: Path):
        try:
            if self.model is None:
                raise RuntimeError("Model yüklü değil.")
            lines = []
            total = len(files)
            for i, p in enumerate(files, 1):
                try:
                    pil = Image.open(p)
                    label, conf, p_normal = self.predict_pil(pil)
                    lines.append(f"|{p.name}|{'Normal' if 'Normal' in label else 'Pnömoni'}|")
                except Exception:
                    lines.append(f"|{p.name}|HATA|")
                self.result_label.configure(text=f"Batch: {i}/{total}")
                self.pb.set(i / total)
                self.update_idletasks()

            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

            self.result_label.configure(text=f"Batch tamamlandı → {out_path.name}", text_color="#7CFC00")
            self.detail_label.configure(text=f"{len(files)} dosya işlendi. Sonuçlar TXT'ye yazıldı.")
        except Exception as e:
            messagebox.showerror("Batch Hatası", str(e))
        finally:
            self.disable_actions(False)

    def disable_actions(self, busy: bool):
        state = "disabled" if busy else "normal"
        for w in [self.btn_load_model, self.btn_open_image, self.btn_batch_folder]:
            w.configure(state=state)

if __name__ == "__main__":
    app = App()
    app.mainloop()
