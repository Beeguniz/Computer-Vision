# modules/restoration_morphology.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk


class RestorationMorphologyFrame(ttk.Frame):
    """
    Màn hình mô-đun: Image Restoration & Morphological Processing

    Phần 1 – Image Restoration:
        - Mở ảnh grayscale
        - Thêm nhiễu:
            + Gaussian noise
            + Salt & Pepper noise
        - Khôi phục:
            + Mean filter
            + Median filter

    Phần 2 – Morphological Processing (trên ảnh nhị phân):
        - Tạo ảnh nhị phân bằng ngưỡng (threshold)
        - Phép hình thái:
            + Dilation
            + Erosion
            + Opening
            + Closing
            + Boundary (biên ảnh)
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # Ảnh gốc / nhiễu / khôi phục / nhị phân / hình thái (PIL Image, grayscale)
        self.image_orig = None
        self.image_noisy = None
        self.image_restored = None
        self.image_binary = None
        self.image_morph = None

        # PhotoImage cho canvas
        self.tk_orig = None
        self.tk_restored = None
        self.tk_binary = None
        self.tk_morph = None

        # Canvas size
        self.canvas_w = 260
        self.canvas_h = 260

        # Biến điều khiển – Restoration
        self.noise_type_var = tk.StringVar(value="gaussian")
        self.gauss_sigma_var = tk.DoubleVar(value=15.0)
        self.sp_amount_var = tk.DoubleVar(value=0.05)

        self.filter_type_var = tk.StringVar(value="median")
        self.filter_size_var = tk.IntVar(value=3)

        # Biến điều khiển – Morphology
        self.thresh_var = tk.IntVar(value=128)
        self.morph_op_var = tk.StringVar(value="dilation")
        self.se_size_var = tk.IntVar(value=3)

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
            text="Khôi phục ảnh & Xử lý hình thái học (Mở rộng cửa sổ để sử dụng đầy đủ chức năng)",
            style="Header.TLabel",
            justify="left"
        )
        title_label.pack(side="left", padx=(10, 0))

        # ---------- MAIN LAYOUT ----------
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True)

        left_frame = ttk.Frame(main_frame)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        right_frame = ttk.Labelframe(
            main_frame,
            text="Ảnh gốc / Khôi phục / Nhị phân / Hình thái học",
            style="Section.TLabelframe",
        )
        right_frame.grid(row=0, column=1, sticky="nsew", pady=5)

        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=2)
        main_frame.grid_rowconfigure(0, weight=1)

        # ---------- LEFT: 2 nhóm chức năng ----------
        # 1) Image Restoration
        restore_frame = ttk.Labelframe(
            left_frame,
            text="Image Restoration (Noise & Filtering)",
            style="Section.TLabelframe",
        )
        restore_frame.pack(fill="x", padx=0, pady=(0, 5))

        btn_open = ttk.Button(
            restore_frame,
            text="Mở ảnh nguồn (Source)...",
            command=self.open_source_image,
        )
        btn_open.pack(fill="x", padx=8, pady=(8, 4))

        ttk.Label(
            restore_frame,
            text="Chọn loại nhiễu cần thêm:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(4, 2))

        rb_g = ttk.Radiobutton(
            restore_frame, text="Gaussian noise",
            value="gaussian", variable=self.noise_type_var
        )
        rb_g.pack(anchor="w", padx=18)

        rb_sp = ttk.Radiobutton(
            restore_frame, text="Salt & Pepper noise",
            value="salt_pepper", variable=self.noise_type_var
        )
        rb_sp.pack(anchor="w", padx=18, pady=(0, 2))

        # Tham số Gaussian sigma
        sigma_frame = ttk.Frame(restore_frame)
        sigma_frame.pack(fill="x", padx=8, pady=(2, 2))
        ttk.Label(sigma_frame, text="σ (Gaussian):", style="Info.TLabel").pack(
            side="left"
        )
        sigma_entry = ttk.Entry(
            sigma_frame,
            textvariable=self.gauss_sigma_var,
            width=6
        )
        sigma_entry.pack(side="right")

        # Tham số S&P amount
        sp_frame = ttk.Frame(restore_frame)
        sp_frame.pack(fill="x", padx=8, pady=(2, 4))
        ttk.Label(sp_frame, text="Amount S&P (0–1):", style="Info.TLabel").pack(
            side="left"
        )
        sp_entry = ttk.Entry(
            sp_frame,
            textvariable=self.sp_amount_var,
            width=6
        )
        sp_entry.pack(side="right")

        btn_add_noise = ttk.Button(
            restore_frame,
            text="Thêm nhiễu vào ảnh",
            command=self.add_noise,
        )
        btn_add_noise.pack(fill="x", padx=8, pady=(4, 2))

        ttk.Separator(restore_frame, orient="horizontal").pack(
            fill="x", padx=8, pady=(6, 4)
        )

        ttk.Label(
            restore_frame,
            text="Chọn bộ lọc khôi phục:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(4, 2))

        filter_combo = ttk.Combobox(
            restore_frame,
            textvariable=self.filter_type_var,
            state="readonly",
            values=[
                "mean",     # Mean (average) filter
                "median",   # Median filter
            ],
        )
        filter_combo.pack(fill="x", padx=8, pady=(0, 2))

        size_frame = ttk.Frame(restore_frame)
        size_frame.pack(fill="x", padx=8, pady=(2, 4))
        ttk.Label(size_frame, text="Kích thước kernel (3,5,7):",
                  style="Info.TLabel").pack(side="left")
        size_spin = ttk.Spinbox(
            size_frame,
            textvariable=self.filter_size_var,
            from_=3, to=9, increment=2,
            width=4
        )
        size_spin.pack(side="right")

        btn_restore = ttk.Button(
            restore_frame,
            text="Áp dụng khôi phục (Restoration)",
            command=self.apply_restoration,
        )
        btn_restore.pack(fill="x", padx=8, pady=(4, 2))

        btn_reset_rest = ttk.Button(
            restore_frame,
            text="Khôi phục về ảnh gốc",
            command=self.reset_restoration,
        )
        btn_reset_rest.pack(fill="x", padx=8, pady=(0, 8))

        # 2) Morphological Processing
        morph_frame = ttk.Labelframe(
            left_frame,
            text="Morphological Processing (Binary Image)",
            style="Section.TLabelframe",
        )
        morph_frame.pack(fill="both", expand=True, padx=0, pady=(5, 0))

        ttk.Label(
            morph_frame,
            text="Ngưỡng tạo ảnh nhị phân (0–255):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(6, 2))

        thresh_scale = ttk.Scale(
            morph_frame,
            from_=0,
            to=255,
            orient="horizontal",
            command=lambda v: self.thresh_var.set(int(float(v))),
        )
        thresh_scale.set(self.thresh_var.get())
        thresh_scale.pack(fill="x", padx=8, pady=(0, 2))

        self.thresh_label = ttk.Label(
            morph_frame,
            text=f"Threshold = {self.thresh_var.get()}",
            style="Info.TLabel",
        )
        self.thresh_label.pack(anchor="e", padx=8, pady=(0, 4))
        self.thresh_var.trace_add("write", self._update_thresh_label)

        btn_make_binary = ttk.Button(
            morph_frame,
            text="Tạo ảnh nhị phân từ ảnh hiện tại",
            command=self.make_binary_image,
        )
        btn_make_binary.pack(fill="x", padx=8, pady=(2, 4))

        ttk.Separator(morph_frame, orient="horizontal").pack(
            fill="x", padx=8, pady=(6, 4)
        )

        ttk.Label(
            morph_frame,
            text="Chọn phép hình thái:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(4, 2))

        morph_combo = ttk.Combobox(
            morph_frame,
            textvariable=self.morph_op_var,
            state="readonly",
            values=[
                "dilation",
                "erosion",
                "opening",
                "closing",
                "boundary",
            ],
        )
        morph_combo.pack(fill="x", padx=8, pady=(0, 2))

        se_frame = ttk.Frame(morph_frame)
        se_frame.pack(fill="x", padx=8, pady=(2, 4))
        ttk.Label(
            se_frame,
            text="Kích thước SE (odd):",
            style="Info.TLabel",
        ).pack(side="left")
        se_spin = ttk.Spinbox(
            se_frame,
            textvariable=self.se_size_var,
            from_=3, to=11, increment=2,
            width=4
        )
        se_spin.pack(side="right")

        btn_morph = ttk.Button(
            morph_frame,
            text="Áp dụng phép hình thái",
            command=self.apply_morphology,
        )
        btn_morph.pack(fill="x", padx=8, pady=(4, 2))

        btn_reset_morph = ttk.Button(
            morph_frame,
            text="Xóa kết quả hình thái (giữ ảnh nhị phân)",
            command=self.reset_morphology,
        )
        btn_reset_morph.pack(fill="x", padx=8, pady=(0, 8))

        # ---------- RIGHT: 2x2 CANVAS ----------
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_columnconfigure(1, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)
        right_frame.grid_rowconfigure(1, weight=1)

        # Hàng trên: Ảnh gốc/nhiễu & Ảnh khôi phục
        top_left = ttk.Frame(right_frame)
        top_left.grid(row=0, column=0, sticky="nsew", padx=(5, 2), pady=5)
        ttk.Label(top_left, text="Ảnh gốc / nhiễu", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )
        self.canvas_orig_noisy = tk.Canvas(
            top_left,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_orig_noisy.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        top_right = ttk.Frame(right_frame)
        top_right.grid(row=0, column=1, sticky="nsew", padx=(2, 5), pady=5)
        ttk.Label(top_right, text="Ảnh sau khôi phục", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )
        self.canvas_restored = tk.Canvas(
            top_right,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_restored.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Hàng dưới: Ảnh nhị phân & Hình thái học
        bottom_left = ttk.Frame(right_frame)
        bottom_left.grid(row=1, column=0, sticky="nsew", padx=(5, 2), pady=5)
        ttk.Label(bottom_left, text="Ảnh nhị phân", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )
        self.canvas_binary = tk.Canvas(
            bottom_left,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_binary.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        bottom_right = ttk.Frame(right_frame)
        bottom_right.grid(row=1, column=1, sticky="nsew", padx=(2, 5), pady=5)
        ttk.Label(bottom_right, text="Ảnh sau hình thái học", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )
        self.canvas_morph = tk.Canvas(
            bottom_right,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_morph.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Bind resize
        self.canvas_orig_noisy.bind(
            "<Configure>", lambda e: self._redraw_canvas("orig_noisy")
        )
        self.canvas_restored.bind(
            "<Configure>", lambda e: self._redraw_canvas("restored")
        )
        self.canvas_binary.bind(
            "<Configure>", lambda e: self._redraw_canvas("binary")
        )
        self.canvas_morph.bind(
            "<Configure>", lambda e: self._redraw_canvas("morph")
        )

    # =====================================================
    # NAVIGATION
    # =====================================================
    def _on_back_clicked(self):
        if callable(self.on_back):
            self.on_back()

    # =====================================================
    # UTILS – LABEL
    # =====================================================
    def _update_thresh_label(self, *args):
        if hasattr(self, "thresh_label"):
            self.thresh_label.config(text=f"Threshold = {self.thresh_var.get()}")

    # =====================================================
    # IMAGE IO
    # =====================================================
    def open_source_image(self):
        filetypes = [
            ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
            ("All files", "*.*"),
        ]
        filepath = filedialog.askopenfilename(
            title="Chọn ảnh nguồn (Source)", filetypes=filetypes
        )
        if not filepath:
            return

        try:
            img = Image.open(filepath)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh:\n{e}")
            return

        # Chuyển grayscale và giới hạn kích thước
        img_gray = img.convert("L")
        max_side = 256
        w, h = img_gray.size
        scale = min(max_side / w, max_side / h, 1.0)
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            img_gray = img_gray.resize((new_w, new_h), Image.BILINEAR)

        self.image_orig = img_gray
        self.image_noisy = img_gray.copy()
        self.image_restored = None
        self.image_binary = None
        self.image_morph = None

        self._update_all_displays()

    # =====================================================
    # UPDATE DISPLAY
    # =====================================================
    def _update_all_displays(self):
        # Hàng trên
        if self.image_noisy is not None:
            self._draw_image_on_canvas(
                self.image_noisy, self.canvas_orig_noisy, which="orig_noisy"
            )
        elif self.image_orig is not None:
            self._draw_image_on_canvas(
                self.image_orig, self.canvas_orig_noisy, which="orig_noisy"
            )

        if self.image_restored is not None:
            self._draw_image_on_canvas(
                self.image_restored, self.canvas_restored, which="restored"
            )
        else:
            img = self.image_noisy or self.image_orig
            if img is not None:
                self._draw_image_on_canvas(
                    img, self.canvas_restored, which="restored"
                )

        # Hàng dưới
        if self.image_binary is not None:
            self._draw_image_on_canvas(
                self.image_binary, self.canvas_binary, which="binary"
            )
        else:
            self.canvas_binary.delete("all")

        if self.image_morph is not None:
            self._draw_image_on_canvas(
                self.image_morph, self.canvas_morph, which="morph"
            )
        else:
            img = self.image_binary
            if img is not None:
                self._draw_image_on_canvas(
                    img, self.canvas_morph, which="morph"
                )
            else:
                self.canvas_morph.delete("all")

    def _redraw_canvas(self, which: str):
        if which == "orig_noisy":
            img = self.image_noisy or self.image_orig
            if img is not None:
                self._draw_image_on_canvas(
                    img, self.canvas_orig_noisy, which="orig_noisy"
                )
        elif which == "restored":
            img = self.image_restored or self.image_noisy or self.image_orig
            if img is not None:
                self._draw_image_on_canvas(
                    img, self.canvas_restored, which="restored"
                )
        elif which == "binary":
            if self.image_binary is not None:
                self._draw_image_on_canvas(
                    self.image_binary, self.canvas_binary, which="binary"
                )
        elif which == "morph":
            img = self.image_morph or self.image_binary
            if img is not None:
                self._draw_image_on_canvas(
                    img, self.canvas_morph, which="morph"
                )

    def _draw_image_on_canvas(self, img: Image.Image, canvas: tk.Canvas, which: str):
        if img is None:
            return

        canvas.update_idletasks()
        c_w = canvas.winfo_width() or self.canvas_w
        c_h = canvas.winfo_height() or self.canvas_h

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

        if which == "orig_noisy":
            self.tk_orig = tk_img
        elif which == "restored":
            self.tk_restored = tk_img
        elif which == "binary":
            self.tk_binary = tk_img
        elif which == "morph":
            self.tk_morph = tk_img

    # =====================================================
    # NOISE & RESTORATION
    # =====================================================
    def add_noise(self):
        if self.image_orig is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
            return

        arr = np.array(self.image_orig, dtype=np.float32)
        noise_type = self.noise_type_var.get()

        if noise_type == "gaussian":
            sigma = float(self.gauss_sigma_var.get())
            if sigma <= 0:
                sigma = 1.0
            noise = np.random.normal(0.0, sigma, arr.shape)
            noisy = arr + noise
            noisy = np.clip(noisy, 0, 255)
            noisy = noisy.astype(np.uint8)
        elif noise_type == "salt_pepper":
            amount = float(self.sp_amount_var.get())
            amount = max(0.0, min(amount, 1.0))
            noisy = arr.copy()
            # số pixel bị nhiễu
            num_sp = int(amount * noisy.size)
            # random chỉ số
            coords = np.random.choice(noisy.size, num_sp, replace=False)
            # nửa là muối, nửa là tiêu
            half = num_sp // 2
            flat = noisy.flatten()
            flat[coords[:half]] = 0
            flat[coords[half:]] = 255
            noisy = flat.reshape(noisy.shape).astype(np.uint8)
        else:
            # không chọn đúng type, giữ ảnh gốc
            noisy = arr.astype(np.uint8)

        self.image_noisy = Image.fromarray(noisy)
        self.image_restored = None  # reset
        self._update_all_displays()

    def reset_restoration(self):
        if self.image_orig is None:
            return
        self.image_noisy = self.image_orig.copy()
        self.image_restored = None
        self._update_all_displays()

    def apply_restoration(self):
        if self.image_noisy is None:
            if self.image_orig is None:
                messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
                return
            # nếu chưa thêm nhiễu, dùng ảnh gốc
            arr = np.array(self.image_orig, dtype=np.uint8)
        else:
            arr = np.array(self.image_noisy, dtype=np.uint8)

        ftype = self.filter_type_var.get()
        k = int(self.filter_size_var.get())
        if k <= 1:
            k = 3
        if k % 2 == 0:
            k += 1
        self.filter_size_var.set(k)

        if ftype == "mean":
            restored = self._mean_filter(arr, k)
        elif ftype == "median":
            restored = self._median_filter(arr, k)
        else:
            restored = arr.copy()

        self.image_restored = Image.fromarray(restored.astype(np.uint8))
        self._update_all_displays()

    def _mean_filter(self, arr: np.ndarray, k: int) -> np.ndarray:
        pad = k // 2
        padded = np.pad(arr, pad, mode="edge")
        H, W = arr.shape
        out = np.zeros_like(arr, dtype=np.float32)

        for i in range(H):
            for j in range(W):
                window = padded[i:i + k, j:j + k]
                out[i, j] = np.mean(window)

        out = np.clip(out, 0, 255)
        return out.astype(np.uint8)

    def _median_filter(self, arr: np.ndarray, k: int) -> np.ndarray:
        pad = k // 2
        padded = np.pad(arr, pad, mode="edge")
        H, W = arr.shape
        out = np.zeros_like(arr, dtype=np.float32)

        for i in range(H):
            for j in range(W):
                window = padded[i:i + k, j:j + k]
                out[i, j] = np.median(window)

        out = np.clip(out, 0, 255)
        return out.astype(np.uint8)

    # =====================================================
    # BINARY & MORPHOLOGY
    # =====================================================
    def make_binary_image(self):
        """
        Tạo ảnh nhị phân từ ảnh hiện tại:
        - ưu tiên dùng ảnh sau khôi phục
        - nếu chưa có thì dùng ảnh nhiễu
        - nếu chưa có thì dùng ảnh gốc
        """
        img = self.image_restored or self.image_noisy or self.image_orig
        if img is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh và/hoặc khôi phục trước.")
            return

        arr = np.array(img, dtype=np.uint8)
        t = int(self.thresh_var.get())
        t = max(0, min(t, 255))
        binary = (arr >= t).astype(np.uint8) * 255

        self.image_binary = Image.fromarray(binary)
        self.image_morph = None
        self._update_all_displays()

    def reset_morphology(self):
        """
        Xóa kết quả hình thái, giữ ảnh nhị phân.
        """
        self.image_morph = None
        self._update_all_displays()

    def apply_morphology(self):
        if self.image_binary is None:
            messagebox.showinfo("Thông báo", "Vui lòng tạo ảnh nhị phân trước.")
            return

        op = self.morph_op_var.get()
        k = int(self.se_size_var.get())
        if k <= 1:
            k = 3
        if k % 2 == 0:
            k += 1
        self.se_size_var.set(k)

        bin_arr = np.array(self.image_binary, dtype=np.uint8)
        # chuyển sang 0/1 để thao tác
        bin01 = (bin_arr > 0).astype(np.uint8)

        if op == "dilation":
            result01 = self._dilation(bin01, k)
        elif op == "erosion":
            result01 = self._erosion(bin01, k)
        elif op == "opening":
            er = self._erosion(bin01, k)
            result01 = self._dilation(er, k)
        elif op == "closing":
            dl = self._dilation(bin01, k)
            result01 = self._erosion(dl, k)
        elif op == "boundary":
            er = self._erosion(bin01, k)
            # Boundary = A - (A ⊖ B)
            result01 = bin01 - er
            result01[result01 < 0] = 0
        else:
            result01 = bin01

        result = (result01 > 0).astype(np.uint8) * 255
        self.image_morph = Image.fromarray(result)
        self._update_all_displays()

    def _dilation(self, arr01: np.ndarray, k: int) -> np.ndarray:
        pad = k // 2
        padded = np.pad(arr01, pad, mode="constant", constant_values=0)
        H, W = arr01.shape
        out = np.zeros_like(arr01, dtype=np.uint8)

        for i in range(H):
            for j in range(W):
                window = padded[i:i + k, j:j + k]
                out[i, j] = 1 if np.max(window) == 1 else 0

        return out

    def _erosion(self, arr01: np.ndarray, k: int) -> np.ndarray:
        pad = k // 2
        padded = np.pad(arr01, pad, mode="constant", constant_values=0)
        H, W = arr01.shape
        out = np.zeros_like(arr01, dtype=np.uint8)

        for i in range(H):
            for j in range(W):
                window = padded[i:i + k, j:j + k]
                out[i, j] = 1 if np.min(window) == 1 else 0

        return out

