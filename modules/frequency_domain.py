# modules/frequency_domain.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk


class FrequencyDomainFrame(ttk.Frame):
    """
    Màn hình mô-đun: Frequency Domain Processing (FFT)

    - Hiển thị ảnh gốc + phổ biên độ (Magnitude Spectrum)
    - Áp dụng bộ lọc trong miền tần số:
        + Ideal Low-pass / High-pass
        + Gaussian Low-pass / High-pass
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # Ảnh gốc (PIL Image, grayscale) và ảnh sau lọc
        self.image_orig = None       # PIL Image
        self.image_filt = None       # PIL Image

        # Phổ biên độ (PIL Image) cho gốc và sau lọc
        self.orig_spec_img = None    # PIL Image
        self.filt_spec_img = None    # PIL Image

        # Mảng numpy tương ứng (chủ yếu để tham khảo / debug)
        self.orig_arr = None
        self.filt_arr = None

        # Giữ reference cho PhotoImage
        self.tk_orig_img = None
        self.tk_orig_spec = None
        self.tk_filt_img = None
        self.tk_filt_spec = None

        # Kích thước canvas
        self.img_canvas_w = 260
        self.img_canvas_h = 260
        self.spec_canvas_w = 260
        self.spec_canvas_h = 260

        # Biến điều khiển
        self.filter_var = tk.StringVar(value="Ideal Low-pass")
        self.cutoff_var = tk.IntVar(value=40)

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
            text="Xử lý Miền Tần số – Frequency Domain Filtering (FFT)",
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
            text="Thiết lập bộ lọc trong miền tần số",
            style="Section.TLabelframe",
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        # Phải: 2 hàng (gốc / sau lọc), mỗi hàng gồm 2 cột (ảnh / spectrum)
        right_frame = ttk.Labelframe(
            main_frame,
            text="Ảnh và phổ biên độ (Magnitude Spectrum)",
            style="Section.TLabelframe",
        )
        right_frame.grid(row=0, column=1, sticky="nsew", pady=5)

        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=3)
        main_frame.grid_rowconfigure(0, weight=1)

        # ---------- LEFT: CONTROL ----------
        btn_open_src = ttk.Button(
            left_frame,
            text="Mở ảnh nguồn (Source)...",
            command=self.open_source_image,
        )
        btn_open_src.pack(fill="x", padx=8, pady=(8, 4))

        ttk.Label(
            left_frame,
            text="Chọn loại bộ lọc (Filter type):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(4, 2))

        filter_combo = ttk.Combobox(
            left_frame,
            textvariable=self.filter_var,
            state="readonly",
            values=[
                "Ideal Low-pass",
                "Ideal High-pass",
                "Gaussian Low-pass",
                "Gaussian High-pass",
            ],
        )
        filter_combo.pack(fill="x", padx=8)

        hint_label = ttk.Label(
            left_frame,
            text=(
                "Gợi ý:\n"
                "- Low-pass: làm mượt (blur)\n"
                "- High-pass: làm sắc nét (edge)\n"
                "Dùng để minh họa mối liên hệ\n"
                "giữa không gian ảnh và miền tần số."
            ),
            style="Info.TLabel",
            justify="left",
            wraplength=260,
        )
        hint_label.pack(fill="x", padx=8, pady=(4, 6))

        # Cutoff radius
        cutoff_frame = ttk.Frame(left_frame)
        cutoff_frame.pack(fill="x", padx=8, pady=(4, 2))

        ttk.Label(
            cutoff_frame, text="Cutoff radius:", style="Info.TLabel"
        ).pack(side="left")

        self.cutoff_label = ttk.Label(
            cutoff_frame, text=str(self.cutoff_var.get()), style="Info.TLabel"
        )
        self.cutoff_label.pack(side="right")

        cutoff_scale = ttk.Scale(
            left_frame,
            from_=5,
            to=150,
            orient="horizontal",
            command=lambda v: self._on_cutoff_changed(v),
        )
        cutoff_scale.set(self.cutoff_var.get())
        cutoff_scale.pack(fill="x", padx=8, pady=(0, 4))

        btn_apply = ttk.Button(
            left_frame,
            text="Áp dụng bộ lọc tần số",
            command=self.apply_filter,
        )
        btn_apply.pack(fill="x", padx=8, pady=(6, 3))

        btn_reset = ttk.Button(
            left_frame,
            text="Khôi phục (xóa bộ lọc)",
            command=self.reset_filtered,
        )
        btn_reset.pack(fill="x", padx=8, pady=(0, 8))

        note = ttk.Label(
            left_frame,
            text=(
                "Gợi ý cho thực hành:\n"
                "- So sánh ảnh gốc / sau lọc.\n"
                "- Quan sát phổ biên độ thay đổi\n"
                "  khi dùng Low-pass vs High-pass.\n"
            ),
            style="Info.TLabel",
            justify="left",
            wraplength=260,
        )
        note.pack(fill="x", padx=8, pady=(2, 8))

        # ---------- RIGHT: DISPLAY ----------
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_columnconfigure(1, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)
        right_frame.grid_rowconfigure(1, weight=1)

        # Hàng trên: ảnh gốc + spectrum
        top_left = ttk.Frame(right_frame)
        top_left.grid(row=0, column=0, sticky="nsew", padx=(5, 2), pady=(5, 3))

        ttk.Label(top_left, text="Ảnh gốc", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )
        self.canvas_orig_img = tk.Canvas(
            top_left,
            width=self.img_canvas_w,
            height=self.img_canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_orig_img.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        top_right = ttk.Frame(right_frame)
        top_right.grid(row=0, column=1, sticky="nsew", padx=(2, 5), pady=(5, 3))

        ttk.Label(top_right, text="Spectrum ảnh gốc", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )
        self.canvas_orig_spec = tk.Canvas(
            top_right,
            width=self.spec_canvas_w,
            height=self.spec_canvas_h,
            bg="#000000",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_orig_spec.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Hàng dưới: ảnh sau lọc + spectrum sau lọc
        bottom_left = ttk.Frame(right_frame)
        bottom_left.grid(row=1, column=0, sticky="nsew", padx=(5, 2), pady=(3, 5))

        ttk.Label(bottom_left, text="Ảnh sau lọc", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )
        self.canvas_filt_img = tk.Canvas(
            bottom_left,
            width=self.img_canvas_w,
            height=self.img_canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_filt_img.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        bottom_right = ttk.Frame(right_frame)
        bottom_right.grid(row=1, column=1, sticky="nsew", padx=(2, 5), pady=(3, 5))

        ttk.Label(bottom_right, text="Spectrum sau lọc", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )
        self.canvas_filt_spec = tk.Canvas(
            bottom_right,
            width=self.spec_canvas_w,
            height=self.spec_canvas_h,
            bg="#000000",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_filt_spec.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Bind sự kiện resize để vẽ lại ảnh
        self.canvas_orig_img.bind(
            "<Configure>", lambda e: self._redraw_canvas("orig_img")
        )
        self.canvas_orig_spec.bind(
            "<Configure>", lambda e: self._redraw_canvas("orig_spec")
        )
        self.canvas_filt_img.bind(
            "<Configure>", lambda e: self._redraw_canvas("filt_img")
        )
        self.canvas_filt_spec.bind(
            "<Configure>", lambda e: self._redraw_canvas("filt_spec")
        )

    # =====================================================
    # NAVIGATION
    # =====================================================
    def _on_back_clicked(self):
        if callable(self.on_back):
            self.on_back()

    # =====================================================
    # CONTROL EVENTS
    # =====================================================
    def _on_cutoff_changed(self, value):
        try:
            v = int(float(value))
        except ValueError:
            v = self.cutoff_var.get()
        self.cutoff_var.set(v)
        if hasattr(self, "cutoff_label"):
            self.cutoff_label.config(text=str(v))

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

        # Chuẩn hóa sang grayscale cho xử lý FFT
        img_gray = img.convert("L")
        self.image_orig = img_gray
        self.image_filt = None  # reset

        self._update_all_displays()

    def reset_filtered(self):
        """
        Xóa kết quả lọc, phần dưới hiển thị lại giống ảnh gốc & spectrum gốc.
        """
        self.image_filt = None
        self.filt_spec_img = None
        self._update_all_displays()

    # =====================================================
    # UPDATE DISPLAY
    # =====================================================
    def _update_all_displays(self):
        """
        Cập nhật toàn bộ canvas:
        - Ảnh gốc + spectrum gốc
        - Ảnh sau lọc + spectrum sau lọc (nếu có, không thì dùng lại ảnh gốc)
        """
        if self.image_orig is None:
            # Xóa tất cả canvas nếu chưa có ảnh
            for c in (
                self.canvas_orig_img,
                self.canvas_orig_spec,
                self.canvas_filt_img,
                self.canvas_filt_spec,
            ):
                c.delete("all")
            return

        # Ảnh gốc
        self.orig_arr = np.array(self.image_orig, dtype=np.float32)
        self.orig_spec_img = self._compute_spectrum_image(self.image_orig)

        self._draw_image_on_canvas(self.image_orig, self.canvas_orig_img, "orig_img")
        if self.orig_spec_img is not None:
            self._draw_image_on_canvas(
                self.orig_spec_img, self.canvas_orig_spec, "orig_spec"
            )

        # Ảnh sau lọc
        if self.image_filt is not None:
            self.filt_arr = np.array(self.image_filt, dtype=np.float32)
            self.filt_spec_img = self._compute_spectrum_image(self.image_filt)

            self._draw_image_on_canvas(
                self.image_filt, self.canvas_filt_img, "filt_img"
            )
            if self.filt_spec_img is not None:
                self._draw_image_on_canvas(
                    self.filt_spec_img, self.canvas_filt_spec, "filt_spec"
                )
        else:
            # Chưa lọc: cho phần dưới hiển thị giống phần trên
            self._draw_image_on_canvas(self.image_orig, self.canvas_filt_img, "filt_img")
            if self.orig_spec_img is not None:
                self._draw_image_on_canvas(
                    self.orig_spec_img, self.canvas_filt_spec, "filt_spec"
                )

    def _redraw_canvas(self, which: str):
        """
        Gọi lại khi canvas resize.
        """
        if which == "orig_img" and self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig_img, "orig_img")
        elif which == "orig_spec" and self.orig_spec_img is not None:
            self._draw_image_on_canvas(
                self.orig_spec_img, self.canvas_orig_spec, "orig_spec"
            )
        elif which == "filt_img":
            img = self.image_filt if self.image_filt is not None else self.image_orig
            if img is not None:
                self._draw_image_on_canvas(img, self.canvas_filt_img, "filt_img")
        elif which == "filt_spec":
            spec = (
                self.filt_spec_img
                if self.filt_spec_img is not None
                else self.orig_spec_img
            )
            if spec is not None:
                self._draw_image_on_canvas(
                    spec, self.canvas_filt_spec, "filt_spec"
                )

    # =====================================================
    # DRAWING HELPERS
    # =====================================================
    def _draw_image_on_canvas(
        self, img: Image.Image, canvas: tk.Canvas, which: str
    ):
        """
        Scale ảnh để fit canvas, vẽ từ (0,0).
        """
        if img is None:
            return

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

        # Giữ reference
        if which == "orig_img":
            self.tk_orig_img = tk_img
        elif which == "orig_spec":
            self.tk_orig_spec = tk_img
        elif which == "filt_img":
            self.tk_filt_img = tk_img
        elif which == "filt_spec":
            self.tk_filt_spec = tk_img

    # =====================================================
    # FFT & FILTER
    # =====================================================
    def _compute_spectrum_image(self, img: Image.Image) -> Image.Image:
        """
        Tính magnitude spectrum từ ảnh grayscale (PIL Image) và
        trả về dạng PIL Image (0–255).
        """
        arr = np.array(img.convert("L"), dtype=np.float32)
        F = np.fft.fft2(arr)
        F_shift = np.fft.fftshift(F)

        return self._spectrum_from_fft(F_shift)

    def _spectrum_from_fft(self, F_shift: np.ndarray) -> Image.Image:
        """
        Tính ảnh spectrum (log scale + normalize) từ FFT đã shift.
        """
        magnitude = np.abs(F_shift)
        magnitude += 1e-8  # tránh log(0)
        mag_log = np.log(magnitude)
        mag_log -= mag_log.min()
        if mag_log.max() > 0:
            mag_log = mag_log / mag_log.max()
        mag_uint8 = (mag_log * 255).astype(np.uint8)
        return Image.fromarray(mag_uint8)

    def _create_filter_mask(self, shape, filter_type: str, cutoff: int) -> np.ndarray:
        """
        Tạo mask 2D (numpy array) cho bộ lọc:
        - shape: (H, W)
        - filter_type: text
        - cutoff: bán kính cắt
        """
        rows, cols = shape
        crow, ccol = rows // 2, cols // 2

        # Lưới tọa độ
        y = np.arange(rows) - crow
        x = np.arange(cols) - ccol
        X, Y = np.meshgrid(x, y)
        D2 = X * X + Y * Y
        D = np.sqrt(D2)

        max_radius = max(1, min(crow, ccol) - 1)
        D0 = max(1, min(int(cutoff), max_radius))

        mask = np.zeros((rows, cols), dtype=np.float32)

        if filter_type == "Ideal Low-pass":
            mask[D <= D0] = 1.0

        elif filter_type == "Ideal High-pass":
            mask[D > D0] = 1.0

        elif filter_type == "Gaussian Low-pass":
            mask = np.exp(-D2 / (2.0 * (D0 ** 2)))

        elif filter_type == "Gaussian High-pass":
            lp = np.exp(-D2 / (2.0 * (D0 ** 2)))
            mask = 1.0 - lp

        return mask

    def apply_filter(self):
        if self.image_orig is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh nguồn trước.")
            return

        filter_type = self.filter_var.get()
        cutoff = self.cutoff_var.get()

        try:
            arr = np.array(self.image_orig.convert("L"), dtype=np.float32)
            H, W = arr.shape

            # FFT
            F = np.fft.fft2(arr)
            F_shift = np.fft.fftshift(F)

            # Mask
            mask = self._create_filter_mask((H, W), filter_type, cutoff)

            # Áp dụng mask trong miền tần số
            F_filt_shift = F_shift * mask

            # Spectrum sau lọc
            self.filt_spec_img = self._spectrum_from_fft(F_filt_shift)

            # IFFT về miền không gian
            F_filt = np.fft.ifftshift(F_filt_shift)
            img_back = np.fft.ifft2(F_filt)
            img_back = np.abs(img_back)

            # Chuẩn hóa 0–255
            img_back -= img_back.min()
            if img_back.max() > 0:
                img_back = img_back / img_back.max()
            img_uint8 = (img_back * 255).astype(np.uint8)

            self.image_filt = Image.fromarray(img_uint8)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi xử lý Frequency Domain:\n{e}")
            return

        self._update_all_displays()
