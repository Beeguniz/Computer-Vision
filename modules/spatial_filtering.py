# modules/spatial_filtering.py
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk


class SpatialFilteringFrame(ttk.Frame):
    """
    Màn hình mô-đun: Spatial Filtering

    - Correlation (Tương quan)
    - Convolution (Tích chập)
    - Smoothing linear filter (Bộ lọc làm mượt tuyến tính)
    - Median filter (Bộ lọc trung vị)
    - Sharpening (Làm sắc nét)
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # Ảnh gốc màu, ảnh xám, ảnh sau lọc (xám)
        self.image_orig_color = None   # PIL RGB
        self.image_orig_gray = None    # PIL L
        self.image_proc_gray = None    # PIL L
        self.src_path = None

        # PhotoImage hiển thị
        self.orig_tk = None
        self.proc_tk = None

        # Kích thước canvas ảnh
        self.img_canvas_w = 520
        self.img_canvas_h = 260

        # Biến điều khiển
        self.op_var = tk.StringVar(value="correlation")
        # Kernel size cho smoothing / median
        self.ksize_var = tk.IntVar(value=3)
        # Chọn loại kernel cho correlation/convolution
        self.kernel_type_var = tk.StringVar(value="edge")  # edge / box
        # Hệ số sharpening
        self.sharp_amount_var = tk.DoubleVar(value=1.0)

        self._build_ui()

    # =====================================================
    # UI
    # =====================================================
    def _build_ui(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 10, "bold"))
        style.configure("Info.TLabel", font=("Segoe UI", 9))

        # ---------- HEADER ----------
        header_frame = ttk.Frame(self)
        header_frame.pack(fill="x", pady=(0, 5))

        back_btn = ttk.Button(
            header_frame,
            text="◀ Quay lại Trang chủ",
            command=self._on_back_clicked,
            width=18
        )
        back_btn.pack(side="left")

        title_label = ttk.Label(
            header_frame,
            text="Lọc không gian – Spatial Filtering",
            style="Header.TLabel",
            justify="left"
        )
        title_label.pack(side="left", padx=(10, 0))

        # ---------- MAIN LAYOUT ----------
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True)

        # Trái: control
        left_frame = ttk.Labelframe(
            main_frame,
            text="Thiết lập lọc không gian",
            style="Section.TLabelframe",
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        # Phải: ảnh gốc / ảnh sau lọc (1 cột, 2 hàng)
        right_frame = ttk.Labelframe(
            main_frame,
            text="Ảnh gốc (màu) và ảnh sau lọc (xám)",
            style="Section.TLabelframe",
        )
        right_frame.grid(row=0, column=1, sticky="nsew", pady=5)

        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=2)
        main_frame.grid_rowconfigure(0, weight=1)

        # ---------- LEFT: CONTROL ----------
        btn_open_src = ttk.Button(
            left_frame, text="Mở ảnh...", command=self.open_source_image
        )
        btn_open_src.pack(fill="x", padx=8, pady=(8, 4))

        ttk.Label(
            left_frame, text="Chọn loại lọc:", style="Info.TLabel"
        ).pack(anchor="w", padx=8, pady=(4, 2))

        op_combo = ttk.Combobox(
            left_frame,
            textvariable=self.op_var,
            state="readonly",
            values=[
                "correlation",   # Tương quan
                "convolution",   # Tích chập
                "smoothing",     # Bộ lọc làm mượt tuyến tính
                "median",        # Bộ lọc trung vị
                "sharpening",    # Làm sắc nét
            ],
        )
        op_combo.pack(fill="x", padx=8)
        op_combo.bind("<<ComboboxSelected>>", lambda e: self._rebuild_param_panel())

        hint_label = ttk.Label(
            left_frame,
            text=(
                "correlation: tương quan 2D\n"
                "convolution: tích chập (kernel lật 180°)\n"
                "smoothing: lọc trung bình tuyến tính\n"
                "median: lọc trung vị\n"
                "sharpening: Laplacian sharpening"
            ),
            style="Info.TLabel",
            justify="left",
            wraplength=260,
        )
        hint_label.pack(fill="x", padx=8, pady=(4, 6))

        # Khung tham số động
        self.params_frame = ttk.LabelFrame(
            left_frame,
            text="Tham số lọc",
            style="Section.TLabelframe",
        )
        self.params_frame.pack(fill="both", expand=True, padx=8, pady=(0, 6))

        # Nút áp dụng & khôi phục
        buttons_frame = ttk.Frame(left_frame)
        buttons_frame.pack(fill="x", padx=8, pady=(4, 6))

        btn_apply = ttk.Button(
            buttons_frame,
            text="Áp dụng lọc không gian",
            command=self.apply_operation,
        )
        btn_apply.pack(fill="x", pady=(0, 3))

        btn_reset = ttk.Button(
            buttons_frame,
            text="Khôi phục ảnh gốc",
            command=self.reset_processed,
        )
        btn_reset.pack(fill="x")

        note = ttk.Label(
            left_frame,
            text=(
                "Gợi ý:\n"
                "- So sánh correlation vs convolution\n"
                "  cùng một kernel.\n"
                "- Smoothing vs median vs sharpening\n"
                "  để minh hoạ noise / edge."
            ),
            style="Info.TLabel",
            justify="left",
            wraplength=260,
        )
        note.pack(fill="x", padx=8, pady=(2, 8))

        self._rebuild_param_panel()

        # ---------- RIGHT: IMAGES (1 cột, 2 hàng) ----------
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)
        right_frame.grid_rowconfigure(1, weight=1)

        # Hàng trên: ảnh gốc màu
        orig_block = ttk.Frame(right_frame)
        orig_block.grid(row=0, column=0, sticky="nsew", padx=5, pady=(5, 3))

        ttk.Label(orig_block, text="Ảnh gốc (màu)", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )

        self.canvas_orig_img = tk.Canvas(
            orig_block,
            width=self.img_canvas_w,
            height=self.img_canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_orig_img.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Hàng dưới: ảnh sau lọc xám
        proc_block = ttk.Frame(right_frame)
        proc_block.grid(row=1, column=0, sticky="nsew", padx=5, pady=(3, 5))

        ttk.Label(proc_block, text="Ảnh sau lọc (xám)", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )

        self.canvas_proc_img = tk.Canvas(
            proc_block,
            width=self.img_canvas_w,
            height=self.img_canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_proc_img.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Resize canvas thì scale lại ảnh
        self.canvas_orig_img.bind(
            "<Configure>", lambda e: self._redraw_image_canvas("orig")
        )
        self.canvas_proc_img.bind(
            "<Configure>", lambda e: self._redraw_image_canvas("proc")
        )

    # =====================================================
    # PARAM PANEL
    # =====================================================
    def _clear_param_panel(self):
        for child in self.params_frame.winfo_children():
            child.destroy()

    def _rebuild_param_panel(self):
        self._clear_param_panel()
        op = self.op_var.get()

        if op in ("correlation", "convolution"):
            ttk.Label(
                self.params_frame,
                text="Kernel demo cho correlation / convolution:",
                style="Info.TLabel",
            ).pack(anchor="w", padx=8, pady=(8, 4))

            rb1 = ttk.Radiobutton(
                self.params_frame,
                text="Edge detection (3×3)",
                variable=self.kernel_type_var,
                value="edge",
            )
            rb1.pack(anchor="w", padx=16, pady=(0, 2))

            rb2 = ttk.Radiobutton(
                self.params_frame,
                text="Box smoothing (3×3)",
                variable=self.kernel_type_var,
                value="box",
            )
            rb2.pack(anchor="w", padx=16, pady=(0, 2))

            ttk.Label(
                self.params_frame,
                text=(
                    "Correlation: dùng kernel như nguyên bản.\n"
                    "Convolution: kernel bị lật 180°.\n"
                    "Dùng để minh họa định nghĩa\n"
                    "tích chập 2D trong xử lý ảnh."
                ),
                style="Info.TLabel",
                justify="left",
                wraplength=240,
            ).pack(anchor="w", padx=8, pady=(6, 8))

        elif op == "smoothing":
            ttk.Label(
                self.params_frame,
                text="Kích thước kernel trung bình (odd, 3–15):",
                style="Info.TLabel",
            ).pack(anchor="w", padx=8, pady=(8, 4))

            spin_k = ttk.Spinbox(
                self.params_frame,
                from_=3,
                to=15,
                increment=2,
                textvariable=self.ksize_var,
                width=5,
            )
            spin_k.pack(anchor="w", padx=8, pady=(0, 4))

            ttk.Label(
                self.params_frame,
                text="Smoothing linear filter = average filter.\n"
                     "Làm mượt ảnh, giảm nhiễu tần số cao.",
                style="Info.TLabel",
                justify="left",
                wraplength=240,
            ).pack(anchor="w", padx=8, pady=(4, 8))

        elif op == "median":
            ttk.Label(
                self.params_frame,
                text="Kích thước kernel median (odd, 3–15):",
                style="Info.TLabel",
            ).pack(anchor="w", padx=8, pady=(8, 4))

            spin_k = ttk.Spinbox(
                self.params_frame,
                from_=3,
                to=15,
                increment=2,
                textvariable=self.ksize_var,
                width=5,
            )
            spin_k.pack(anchor="w", padx=8, pady=(0, 4))

            ttk.Label(
                self.params_frame,
                text="Median filter hữu ích với nhiễu salt-and-pepper.",
                style="Info.TLabel",
                justify="left",
                wraplength=240,
            ).pack(anchor="w", padx=8, pady=(4, 8))

        elif op == "sharpening":
            ttk.Label(
                self.params_frame,
                text="Sharpening bằng Laplacian 3×3:",
                style="Info.TLabel",
            ).pack(anchor="w", padx=8, pady=(8, 4))

            ttk.Label(
                self.params_frame,
                text="[ 0 -1  0]\n[-1  4 -1]\n[ 0 -1  0]",
                style="Info.TLabel",
                justify="left",
            ).pack(anchor="w", padx=16, pady=(0, 4))

            ttk.Label(
                self.params_frame,
                text="Hệ số tăng cường k (0.5–2.0):",
                style="Info.TLabel",
            ).pack(anchor="w", padx=8, pady=(6, 4))

            entry_k = ttk.Entry(
                self.params_frame,
                textvariable=self.sharp_amount_var,
                width=10,
            )
            entry_k.pack(anchor="w", padx=8, pady=(0, 4))

            ttk.Label(
                self.params_frame,
                text="g = f + k · Laplacian(f)",
                style="Info.TLabel",
                justify="left",
                wraplength=240,
            ).pack(anchor="w", padx=8, pady=(4, 8))

    # =====================================================
    # NAVIGATION
    # =====================================================
    def _on_back_clicked(self):
        if callable(self.on_back):
            self.on_back()

    # =====================================================
    # IMAGE IO
    # =====================================================
    def open_source_image(self):
        filetypes = [
            ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
            ("All files", "*.*"),
        ]
        filepath = filedialog.askopenfilename(
            title="Chọn ảnh nguồn", filetypes=filetypes
        )
        if not filepath:
            return

        try:
            img = Image.open(filepath)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh:\n{e}")
            return

        self.src_path = filepath
        self.image_orig_color = img.convert("RGB")
        self.image_orig_gray = self.image_orig_color.convert("L")
        self.image_proc_gray = self.image_orig_gray.copy()

        self._update_displays()

    def reset_processed(self):
        if self.image_orig_gray is None:
            return
        self.image_proc_gray = self.image_orig_gray.copy()
        self._update_displays()

    # =====================================================
    # DISPLAY HELPERS
    # =====================================================
    def _update_displays(self):
        if self.image_orig_color is not None:
            self._draw_image_on_canvas(self.image_orig_color, self.canvas_orig_img, "orig")
        if self.image_proc_gray is not None:
            self._draw_image_on_canvas(self.image_proc_gray, self.canvas_proc_img, "proc")

    def _redraw_image_canvas(self, which: str):
        if which == "orig" and self.image_orig_color is not None:
            self._draw_image_on_canvas(self.image_orig_color, self.canvas_orig_img, "orig")
        elif which == "proc" and self.image_proc_gray is not None:
            self._draw_image_on_canvas(self.image_proc_gray, self.canvas_proc_img, "proc")

    def _draw_image_on_canvas(self, img: Image.Image, canvas: tk.Canvas, which: str):
        canvas.update_idletasks()
        c_w = canvas.winfo_width() or self.img_canvas_w
        c_h = canvas.winfo_height() or self.img_canvas_h

        img_w, img_h = img.size
        scale = min(c_w / img_w, c_h / img_h, 1.0)
        disp_w = int(img_w * scale)
        disp_h = int(img_h * scale)
        if disp_w <= 0 or disp_h <= 0:
            return

        disp_img = img.resize((disp_w, disp_h), Image.BILINEAR)
        tk_img = ImageTk.PhotoImage(disp_img)

        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=tk_img)

        if which == "orig":
            self.orig_tk = tk_img
        else:
            self.proc_tk = tk_img

    # =====================================================
    # APPLY FILTER
    # =====================================================
    def apply_operation(self):
        if self.image_orig_gray is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
            return

        op = self.op_var.get()

        try:
            if op in ("correlation", "convolution"):
                kernel = self._get_demo_kernel()
                if op == "correlation":
                    self.image_proc_gray = self._apply_correlation(
                        self.image_orig_gray, kernel
                    )
                else:
                    self.image_proc_gray = self._apply_convolution(
                        self.image_orig_gray, kernel
                    )

            elif op == "smoothing":
                ksize = int(self.ksize_var.get())
                ksize = max(3, min(ksize, 15))
                if ksize % 2 == 0:
                    ksize += 1
                self.image_proc_gray = self._mean_filter(self.image_orig_gray, ksize)

            elif op == "median":
                ksize = int(self.ksize_var.get())
                ksize = max(3, min(ksize, 15))
                if ksize % 2 == 0:
                    ksize += 1
                self.image_proc_gray = self._median_filter(self.image_orig_gray, ksize)

            elif op == "sharpening":
                amount = float(self.sharp_amount_var.get())
                self.image_proc_gray = self._laplacian_sharpen(
                    self.image_orig_gray, amount
                )

            else:
                messagebox.showinfo("Thông báo", "Loại lọc chưa được hỗ trợ.")
                return

        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi lọc ảnh:\n{e}")
            return

        self._update_displays()

    # =====================================================
    # FILTER IMPLEMENTATIONS
    # =====================================================
    def _get_demo_kernel(self) -> np.ndarray:
        """Kernel demo cho correlation/convolution."""
        if self.kernel_type_var.get() == "box":
            # Box smoothing 3×3
            k = np.ones((3, 3), dtype=np.float32) / 9.0
        else:
            # Edge detection kernel 3×3 (kiểu Laplacian)
            k = np.array([[0, -1, 0],
                          [-1, 4, -1],
                          [0, -1, 0]], dtype=np.float32)
        return k

    def _apply_correlation(self, img_gray: Image.Image, kernel: np.ndarray) -> Image.Image:
        arr = np.array(img_gray, dtype=np.float32)
        out = self._correlate2d(arr, kernel)
        # Chuẩn hóa về 0–255 để hiển thị
        out = self._normalize_to_uint8(out)
        return Image.fromarray(out)

    def _apply_convolution(self, img_gray: Image.Image, kernel: np.ndarray) -> Image.Image:
        arr = np.array(img_gray, dtype=np.float32)
        out = self._convolve2d(arr, kernel)
        out = self._normalize_to_uint8(out)
        return Image.fromarray(out)

    def _mean_filter(self, img_gray: Image.Image, ksize: int) -> Image.Image:
        arr = np.array(img_gray, dtype=np.float32)
        kernel = np.ones((ksize, ksize), dtype=np.float32) / (ksize * ksize)
        out = self._correlate2d(arr, kernel)
        out = np.clip(out, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    def _median_filter(self, img_gray: Image.Image, ksize: int) -> Image.Image:
        arr = np.array(img_gray, dtype=np.float32)
        pad = ksize // 2
        arr_pad = np.pad(arr, pad_width=pad, mode="edge")
        h, w = arr.shape
        out = np.zeros_like(arr, dtype=np.float32)

        for i in range(h):
            for j in range(w):
                region = arr_pad[i:i + ksize, j:j + ksize]
                out[i, j] = np.median(region)

        out = np.clip(out, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    def _laplacian_sharpen(self, img_gray: Image.Image, amount: float) -> Image.Image:
        arr = np.array(img_gray, dtype=np.float32)
        kernel = np.array([[0, -1, 0],
                           [-1, 4, -1],
                           [0, -1, 0]], dtype=np.float32)
        lap = self._correlate2d(arr, kernel)
        out = arr + amount * lap
        out = np.clip(out, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    # ---------- Core 2D ops ----------
    def _correlate2d(self, arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Correlation 2D (không lật kernel)."""
        kh, kw = kernel.shape
        pad_h = kh // 2
        pad_w = kw // 2
        arr_pad = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")

        h, w = arr.shape
        out = np.zeros_like(arr, dtype=np.float32)

        for i in range(h):
            for j in range(w):
                region = arr_pad[i:i + kh, j:j + kw]
                out[i, j] = np.sum(region * kernel)
        return out

    def _convolve2d(self, arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Convolution 2D: lật kernel 180° rồi correlation."""
        kernel_flipped = kernel[::-1, ::-1]
        return self._correlate2d(arr, kernel_flipped)

    def _normalize_to_uint8(self, arr: np.ndarray) -> np.ndarray:
        """Chuẩn hóa ma trận float bất kỳ về [0,255] uint8 để hiển thị."""
        min_v = arr.min()
        max_v = arr.max()
        if max_v - min_v < 1e-6:
            return np.zeros_like(arr, dtype=np.uint8)
        norm = (arr - min_v) / (max_v - min_v) * 255.0
        return np.clip(norm, 0, 255).astype(np.uint8)
