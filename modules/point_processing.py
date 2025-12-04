# modules/point_processing.py
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk


class PointProcessingFrame(ttk.Frame):
    """
    Màn hình mô-đun: Image Enhancement (Point Processing)

    Gồm các phép:
    - Ảnh âm (Negative)
    - Ngưỡng (Thresholding)
    - Logarithmic transformation
    - Power-law (Gamma)
    - Grey level slicing
    - Bit-plane slicing
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # Ảnh gốc và ảnh sau xử lý
        self.image_orig = None      # PIL Image
        self.image_proc = None      # PIL Image
        self.image_path = None

        # Ảnh hiển thị (PhotoImage) – phải giữ reference
        self.orig_tk = None
        self.proc_tk = None

        # Kích thước canvas
        # (2 ảnh xếp TRÊN/DƯỚI nên chiều cao không cần quá lớn)
        self.canvas_width = 500
        self.canvas_height = 260

        # Biến điều khiển
        self.op_var = tk.StringVar(value="negative")

        self.thresh_var = tk.IntVar(value=128)
        self.log_c_var = tk.DoubleVar(value=1.0)
        self.gamma_var = tk.DoubleVar(value=0.5)

        self.slice_min_var = tk.IntVar(value=100)
        self.slice_max_var = tk.IntVar(value=200)
        self.slice_only_var = tk.BooleanVar(value=True)

        self.bit_plane_var = tk.IntVar(value=7)

        self._build_ui()

    # =====================================================
    # BUILD UI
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
            text="Tăng cường ảnh – Xử lý theo điểm",
            style="Header.TLabel",
            justify="left"
        )
        title_label.pack(side="left", padx=(10, 0))

        # ---------- MAIN LAYOUT ----------
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True)

        # Bên trái: control
        left_frame = ttk.Labelframe(
            main_frame,
            text="Thiết lập xử lý theo điểm",
            style="Section.TLabelframe"
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        # Bên phải: ảnh (1 cột, 2 hàng)
        right_frame = ttk.Labelframe(
            main_frame,
            text="So sánh ảnh gốc / ảnh sau xử lý",
            style="Section.TLabelframe"
        )
        right_frame.grid(row=0, column=1, sticky="nsew", pady=5)

        main_frame.grid_columnconfigure(0, weight=1)   # control
        main_frame.grid_columnconfigure(1, weight=2)   # images
        main_frame.grid_rowconfigure(0, weight=1)

        # ---------- LEFT: CONTROL ----------
        btn_open = ttk.Button(left_frame, text="Mở ảnh...", command=self.open_image)
        btn_open.pack(fill="x", padx=8, pady=(8, 4))

        op_label = ttk.Label(left_frame, text="Chọn phép biến đổi:", style="Info.TLabel")
        op_label.pack(anchor="w", padx=8, pady=(4, 2))

        op_combo = ttk.Combobox(
            left_frame,
            textvariable=self.op_var,
            state="readonly",
            values=[
                "negative",   # Ảnh âm
                "threshold",  # Ngưỡng
                "log",        # Logarithmic
                "gamma",      # Power-law (Gamma)
                "slice",      # Grey level slicing
                "bitplane",   # Bit-plane slicing
            ],
        )
        op_combo.pack(fill="x", padx=8)
        op_combo.bind("<<ComboboxSelected>>", lambda e: self._rebuild_param_panel())

        hint_label = ttk.Label(
            left_frame,
            text=(
                "negative = Ảnh âm\n"
                "threshold = Ngưỡng\n"
                "log = Logarithmic\n"
                "gamma = Power-law (Gamma)\n"
                "slice = Grey level slicing\n"
                "bitplane = Bit-plane slicing"
            ),
            style="Info.TLabel",
            justify="left",
            wraplength=260,
        )
        hint_label.pack(fill="x", padx=8, pady=(4, 6))

        # Khung tham số
        self.params_frame = ttk.LabelFrame(
            left_frame,
            text="Tham số",
            style="Section.TLabelframe"
        )
        self.params_frame.pack(fill="both", expand=True, padx=8, pady=(0, 6))

        # Nút áp dụng & khôi phục
        buttons_frame = ttk.Frame(left_frame)
        buttons_frame.pack(fill="x", padx=8, pady=(0, 6))

        btn_apply = ttk.Button(
            buttons_frame,
            text="Áp dụng biến đổi",
            command=self.apply_operation
        )
        btn_apply.pack(fill="x", pady=(0, 3))

        btn_reset = ttk.Button(
            buttons_frame,
            text="Khôi phục ảnh gốc",
            command=self.reset_processed
        )
        btn_reset.pack(fill="x")

        note = ttk.Label(
            left_frame,
            text=(
                "Gợi ý:\n"
                "- Thay đổi T, γ, bit-plane\n"
                "  để quan sát độ tương phản.\n"
                "- Liên hệ LUT / point operation."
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

        # Ảnh gốc (hàng trên)
        orig_group = ttk.Frame(right_frame)
        orig_group.grid(row=0, column=0, sticky="nsew", padx=5, pady=(5, 3))

        ttk.Label(
            orig_group,
            text="Ảnh gốc",
            style="Info.TLabel"
        ).pack(anchor="w", padx=2, pady=(0, 2))

        self.canvas_orig = tk.Canvas(
            orig_group,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_orig.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Ảnh sau xử lý (hàng dưới)
        proc_group = ttk.Frame(right_frame)
        proc_group.grid(row=1, column=0, sticky="nsew", padx=5, pady=(3, 5))

        ttk.Label(
            proc_group,
            text="Ảnh sau xử lý",
            style="Info.TLabel"
        ).pack(anchor="w", padx=2, pady=(0, 2))

        self.canvas_proc = tk.Canvas(
            proc_group,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_proc.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Khi resize, scale ảnh lại cho fit khung
        self.canvas_orig.bind("<Configure>", lambda e: self._update_canvas("orig"))
        self.canvas_proc.bind("<Configure>", lambda e: self._update_canvas("proc"))

    # =====================================================
    # PARAM PANEL
    # =====================================================
    def _clear_param_panel(self):
        for child in self.params_frame.winfo_children():
            child.destroy()

    def _rebuild_param_panel(self):
        self._clear_param_panel()
        op = self.op_var.get()

        if op == "threshold":
            self._build_threshold_params()
        elif op == "log":
            self._build_log_params()
        elif op == "gamma":
            self._build_gamma_params()
        elif op == "slice":
            self._build_slice_params()
        elif op == "bitplane":
            self._build_bitplane_params()
        else:
            label = ttk.Label(
                self.params_frame,
                text="Ảnh âm (Negative):\nKhông cần tham số.",
                style="Info.TLabel",
                justify="left",
                wraplength=240,
            )
            label.pack(anchor="w", padx=8, pady=8)

    def _build_threshold_params(self):
        ttk.Label(
            self.params_frame,
            text="Ngưỡng T (0–255):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(8, 4))

        spin = ttk.Spinbox(
            self.params_frame,
            from_=0,
            to=255,
            textvariable=self.thresh_var,
            width=8
        )
        spin.pack(anchor="w", padx=8, pady=(0, 4))

        ttk.Label(
            self.params_frame,
            text="Pixels ≥ T → 255, < T → 0",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(0, 8))

    def _build_log_params(self):
        ttk.Label(
            self.params_frame,
            text="Hệ số c (log transform):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(8, 4))

        entry = ttk.Entry(self.params_frame, textvariable=self.log_c_var, width=10)
        entry.pack(anchor="w", padx=8, pady=(0, 4))

        ttk.Label(
            self.params_frame,
            text="s = c · log(1 + r)\nLàm rõ chi tiết vùng tối.",
            style="Info.TLabel",
            justify="left",
            wraplength=240,
        ).pack(anchor="w", padx=8, pady=(0, 8))

    def _build_gamma_params(self):
        ttk.Label(
            self.params_frame,
            text="Gamma (γ):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(8, 4))

        entry = ttk.Entry(self.params_frame, textvariable=self.gamma_var, width=10)
        entry.pack(anchor="w", padx=8, pady=(0, 4))

        ttk.Label(
            self.params_frame,
            text="s = r^γ (0–1)\nγ < 1: sáng hơn\nγ > 1: tối hơn.",
            style="Info.TLabel",
            justify="left",
            wraplength=240,
        ).pack(anchor="w", padx=8, pady=(0, 8))

    def _build_slice_params(self):
        ttk.Label(
            self.params_frame,
            text="Khoảng mức xám [A, B]:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(8, 4))

        row = ttk.Frame(self.params_frame)
        row.pack(anchor="w", padx=8, pady=(0, 4))

        ttk.Label(row, text="A:", style="Info.TLabel").pack(side="left")
        spin_a = ttk.Spinbox(row, from_=0, to=255, textvariable=self.slice_min_var, width=5)
        spin_a.pack(side="left", padx=(2, 8))

        ttk.Label(row, text="B:", style="Info.TLabel").pack(side="left")
        spin_b = ttk.Spinbox(row, from_=0, to=255, textvariable=self.slice_max_var, width=5)
        spin_b.pack(side="left", padx=(2, 0))

        ttk.Checkbutton(
            self.params_frame,
            text="Chỉ giữ vùng [A,B], nền = 0",
            variable=self.slice_only_var
        ).pack(anchor="w", padx=8, pady=(4, 4))

        ttk.Label(
            self.params_frame,
            text="Nếu bỏ chọn: vùng [A,B] được làm sáng,\n"
                 "nền giữ nguyên.",
            style="Info.TLabel",
            justify="left",
            wraplength=240,
        ).pack(anchor="w", padx=8, pady=(0, 8))

    def _build_bitplane_params(self):
        ttk.Label(
            self.params_frame,
            text="Bit-plane (0–7):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(8, 4))

        spin = ttk.Spinbox(
            self.params_frame,
            from_=0,
            to=7,
            textvariable=self.bit_plane_var,
            width=5
        )
        spin.pack(anchor="w", padx=8, pady=(0, 4))

        ttk.Label(
            self.params_frame,
            text="0 = LSB (bit thấp nhất)\n7 = MSB (bit cao nhất).",
            style="Info.TLabel",
            justify="left",
            wraplength=240,
        ).pack(anchor="w", padx=8, pady=(0, 8))

    # =====================================================
    # NAVIGATION
    # =====================================================
    def _on_back_clicked(self):
        if callable(self.on_back):
            self.on_back()

    # =====================================================
    # IMAGE IO + DISPLAY
    # =====================================================
    def open_image(self):
        filetypes = [
            ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
            ("All files", "*.*"),
        ]
        filepath = filedialog.askopenfilename(
            title="Chọn ảnh", filetypes=filetypes
        )
        if not filepath:
            return

        try:
            img = Image.open(filepath)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh:\n{e}")
            return

        self.image_orig = img.convert("RGB")
        self.image_proc = self.image_orig.copy()
        self.image_path = filepath

        self._update_displays()

    def _update_displays(self):
        if self.image_orig is not None:
            self.orig_tk = self._image_to_canvas(self.image_orig, self.canvas_orig)
        if self.image_proc is not None:
            self.proc_tk = self._image_to_canvas(self.image_proc, self.canvas_proc)

    def _update_canvas(self, which: str):
        """Gọi khi canvas resize để fit lại ảnh."""
        if which == "orig" and self.image_orig is not None:
            self.orig_tk = self._image_to_canvas(self.image_orig, self.canvas_orig)
        elif which == "proc" and self.image_proc is not None:
            self.proc_tk = self._image_to_canvas(self.image_proc, self.canvas_proc)

    def _image_to_canvas(self, img: Image.Image, canvas: tk.Canvas):
        canvas.update_idletasks()
        c_w = canvas.winfo_width() or self.canvas_width
        c_h = canvas.winfo_height() or self.canvas_height

        img_w, img_h = img.size
        # Scale để ảnh VỪA khung, không crop
        scale = min(c_w / img_w, c_h / img_h, 1.0)
        disp_w = int(img_w * scale)
        disp_h = int(img_h * scale)
        if disp_w <= 0 or disp_h <= 0:
            return None

        disp_img = img.resize((disp_w, disp_h), Image.BILINEAR)
        tk_img = ImageTk.PhotoImage(disp_img)

        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=tk_img)
        return tk_img

    def reset_processed(self):
        if self.image_orig is None:
            return
        self.image_proc = self.image_orig.copy()
        self._update_displays()

    # =====================================================
    # APPLY OPERATION
    # =====================================================
    def apply_operation(self):
        if self.image_orig is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
            return

        op = self.op_var.get()

        try:
            if op == "negative":
                self.image_proc = self._negative(self.image_orig)
            elif op == "threshold":
                self.image_proc = self._threshold(self.image_orig, self.thresh_var.get())
            elif op == "log":
                self.image_proc = self._log_transform(self.image_orig, self.log_c_var.get())
            elif op == "gamma":
                self.image_proc = self._gamma_transform(self.image_orig, self.gamma_var.get())
            elif op == "slice":
                self.image_proc = self._grey_level_slicing(
                    self.image_orig,
                    self.slice_min_var.get(),
                    self.slice_max_var.get(),
                    self.slice_only_var.get(),
                )
            elif op == "bitplane":
                self.image_proc = self._bit_plane_slicing(
                    self.image_orig,
                    self.bit_plane_var.get(),
                )
            else:
                messagebox.showinfo("Thông báo", "Phép biến đổi chưa hỗ trợ.")
                return

        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi xử lý ảnh:\n{e}")
            return

        self._update_displays()

    # =====================================================
    # POINT OPERATIONS (NumPy)
    # =====================================================
    def _to_gray_array(self, img: Image.Image) -> np.ndarray:
        gray = img.convert("L")
        arr = np.array(gray, dtype=np.uint8)
        return arr

    def _negative(self, img: Image.Image) -> Image.Image:
        arr = np.array(img, dtype=np.uint8)
        neg = 255 - arr
        return Image.fromarray(neg)

    def _threshold(self, img: Image.Image, T: int) -> Image.Image:
        T = max(0, min(255, int(T)))
        arr = self._to_gray_array(img)
        out = np.where(arr >= T, 255, 0).astype(np.uint8)
        return Image.fromarray(out)

    def _log_transform(self, img: Image.Image, c: float) -> Image.Image:
        if c <= 0:
            c = 1.0
        arr = self._to_gray_array(img).astype(np.float32)
        s = c * np.log1p(arr)
        s = s / s.max() * 255.0
        out = np.clip(s, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    def _gamma_transform(self, img: Image.Image, gamma: float) -> Image.Image:
        if gamma <= 0:
            gamma = 1.0
        arr = self._to_gray_array(img).astype(np.float32)
        arr_norm = arr / 255.0
        s = np.power(arr_norm, gamma)
        s = s / s.max() * 255.0
        out = np.clip(s, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    def _grey_level_slicing(self, img: Image.Image, A: int, B: int, only_slice: bool) -> Image.Image:
        A = max(0, min(255, int(A)))
        B = max(0, min(255, int(B)))
        if A > B:
            A, B = B, A

        arr = self._to_gray_array(img)
        mask = (arr >= A) & (arr <= B)

        if only_slice:
            out = np.zeros_like(arr, dtype=np.uint8)
            out[mask] = 255
        else:
            out = arr.copy()
            out[mask] = 255
        return Image.fromarray(out)

    def _bit_plane_slicing(self, img: Image.Image, k: int) -> Image.Image:
        k = max(0, min(7, int(k)))
        arr = self._to_gray_array(img)
        out = ((arr >> k) & 1) * 255
        out = out.astype(np.uint8)
        return Image.fromarray(out)
