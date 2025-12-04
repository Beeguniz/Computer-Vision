# modules/segmentation.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk


class SegmentationFrame(ttk.Frame):
    """
    Màn hình mô-đun: Image Segmentation

    Các phương pháp minh hoạ:
        - Global Threshold (ngưỡng cố định do người dùng chọn)
        - Otsu's Thresholding (tự động tìm ngưỡng tối ưu)
        - Adaptive Mean Thresholding (ngưỡng cục bộ theo lân cận)
        - Edge-based Segmentation (Sobel + Threshold)

    Tất cả xử lý trên ảnh grayscale.
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # Ảnh gốc & phân đoạn (PIL Image, grayscale hoặc binary)
        self.image_orig = None
        self.image_seg = None

        # Mảng numpy
        self.arr_orig = None
        self.arr_seg = None

        # PhotoImage
        self.tk_orig = None
        self.tk_seg = None

        # Canvas size
        self.canvas_w = 260
        self.canvas_h = 260

        # Biến điều khiển
        self.method_var = tk.StringVar(value="global")
        self.thresh_var = tk.IntVar(value=128)
        self.adapt_window_var = tk.IntVar(value=15)
        self.adapt_C_var = tk.IntVar(value=5)

        self.edge_thresh_var = tk.IntVar(value=80)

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
            text="Phân đoạn ảnh – Image Segmentation",
            style="Header.TLabel",
            justify="left"
        )
        title_label.pack(side="left", padx=(10, 0))

        # ---------- MAIN LAYOUT ----------
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True)

        left_frame = ttk.Labelframe(
            main_frame,
            text="Thiết lập Phân đoạn ảnh",
            style="Section.TLabelframe",
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        right_frame = ttk.Labelframe(
            main_frame,
            text="Ảnh gốc & Kết quả phân đoạn",
            style="Section.TLabelframe",
        )
        right_frame.grid(row=0, column=1, sticky="nsew", pady=5)

        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=2)
        main_frame.grid_rowconfigure(0, weight=1)

        # ---------- LEFT: CONTROL ----------
        btn_open = ttk.Button(
            left_frame,
            text="Mở ảnh nguồn (Source)...",
            command=self.open_source_image,
        )
        btn_open.pack(fill="x", padx=8, pady=(8, 4))

        ttk.Label(
            left_frame,
            text="Chọn phương pháp phân đoạn:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(6, 2))

        method_combo = ttk.Combobox(
            left_frame,
            textvariable=self.method_var,
            state="readonly",
            values=[
                "global",       # Global fixed threshold
                "otsu",         # Otsu's method
                "adaptive",     # Adaptive mean thresholding
                "edge_sobel",   # Edge-based segmentation (Sobel)
            ],
        )
        method_combo.pack(fill="x", padx=8, pady=(0, 4))

        hint_label = ttk.Label(
            left_frame,
            text=(
                "Gợi ý sử dụng trong bài lab:\n"
                "- global: ngưỡng cố định do người dùng chọn.\n"
                "- otsu: tự động tìm ngưỡng tối ưu theo histogram.\n"
                "- adaptive: dùng ngưỡng cục bộ theo lân cận.\n"
                "- edge_sobel: phân đoạn theo biên (biên độ gradient)."
            ),
            style="Info.TLabel",
            wraplength=260,
            justify="left",
        )
        hint_label.pack(fill="x", padx=8, pady=(2, 8))

        # --- Global / Edge threshold slider ---
        ttk.Label(
            left_frame,
            text="Ngưỡng cho Global / Edge (0–255):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(0, 2))

        thresh_scale = ttk.Scale(
            left_frame,
            from_=0,
            to=255,
            orient="horizontal",
            command=lambda v: self._on_thresh_changed(v),
        )
        thresh_scale.set(self.thresh_var.get())
        thresh_scale.pack(fill="x", padx=8, pady=(0, 2))

        self.thresh_label = ttk.Label(
            left_frame,
            text=f"Threshold = {self.thresh_var.get()}",
            style="Info.TLabel",
        )
        self.thresh_label.pack(anchor="e", padx=8, pady=(0, 6))

        # --- Adaptive parameters ---
        adapt_frame = ttk.Labelframe(
            left_frame,
            text="Tham số cho Adaptive Threshold",
            style="Section.TLabelframe",
        )
        adapt_frame.pack(fill="x", padx=0, pady=(0, 8))

        w_frame = ttk.Frame(adapt_frame)
        w_frame.pack(fill="x", padx=8, pady=(6, 2))
        ttk.Label(
            w_frame,
            text="Kích thước cửa sổ (odd):",
            style="Info.TLabel",
        ).pack(side="left")
        adapt_w_spin = ttk.Spinbox(
            w_frame,
            textvariable=self.adapt_window_var,
            from_=3, to=51, increment=2,
            width=4,
        )
        adapt_w_spin.pack(side="right")

        c_frame = ttk.Frame(adapt_frame)
        c_frame.pack(fill="x", padx=8, pady=(2, 6))
        ttk.Label(
            c_frame,
            text="Hệ số C (trừ khỏi mean):",
            style="Info.TLabel",
        ).pack(side="left")
        adapt_c_spin = ttk.Spinbox(
            c_frame,
            textvariable=self.adapt_C_var,
            from_=-50, to=50, increment=1,
            width=4,
        )
        adapt_c_spin.pack(side="right")

        # --- Buttons ---
        btn_segment = ttk.Button(
            left_frame,
            text="Thực hiện phân đoạn",
            command=self.apply_segmentation,
        )
        btn_segment.pack(fill="x", padx=8, pady=(4, 2))

        btn_reset = ttk.Button(
            left_frame,
            text="Khôi phục ảnh gốc",
            command=self.reset_segmentation,
        )
        btn_reset.pack(fill="x", padx=8, pady=(0, 8))

        # ---------- RIGHT: DISPLAY ----------
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)
        right_frame.grid_rowconfigure(1, weight=1)

        # Ảnh gốc
        orig_frame = ttk.Frame(right_frame)
        orig_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=(5, 3))

        ttk.Label(
            orig_frame,
            text="Ảnh gốc (Grayscale)",
            style="Info.TLabel",
        ).pack(anchor="w", padx=2, pady=(0, 2))

        self.canvas_orig = tk.Canvas(
            orig_frame,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_orig.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Ảnh phân đoạn
        seg_frame = ttk.Frame(right_frame)
        seg_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=(3, 5))

        ttk.Label(
            seg_frame,
            text="Kết quả phân đoạn (Binary / Edge map)",
            style="Info.TLabel",
        ).pack(anchor="w", padx=2, pady=(0, 2))

        self.canvas_seg = tk.Canvas(
            seg_frame,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_seg.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Bind resize
        self.canvas_orig.bind(
            "<Configure>", lambda e: self._redraw_canvas("orig")
        )
        self.canvas_seg.bind(
            "<Configure>", lambda e: self._redraw_canvas("seg")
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
    def _on_thresh_changed(self, value):
        try:
            v = int(float(value))
        except ValueError:
            v = self.thresh_var.get()
        self.thresh_var.set(v)
        if hasattr(self, "thresh_label"):
            self.thresh_label.config(text=f"Threshold = {v}")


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

        # Chuyển grayscale và giới hạn kích thước để thao tác nhanh
        img_gray = img.convert("L")
        max_side = 256
        w, h = img_gray.size
        scale = min(max_side / w, max_side / h, 1.0)
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            img_gray = img_gray.resize((new_w, new_h), Image.BILINEAR)

        self.image_orig = img_gray
        self.arr_orig = np.array(img_gray, dtype=np.uint8)
        self.image_seg = None
        self.arr_seg = None

        self._update_displays()

    def reset_segmentation(self):
        if self.image_orig is None:
            return
        self.image_seg = None
        self.arr_seg = None
        self._update_displays()

    # =====================================================
    # DISPLAY
    # =====================================================
    def _update_displays(self):
        if self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig, "orig")

        if self.image_seg is not None:
            self._draw_image_on_canvas(self.image_seg, self.canvas_seg, "seg")
        else:
            # nếu chưa phân đoạn, hiển thị giống ảnh gốc
            if self.image_orig is not None:
                self._draw_image_on_canvas(self.image_orig, self.canvas_seg, "seg")

    def _redraw_canvas(self, which: str):
        if which == "orig" and self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig, "orig")
        elif which == "seg":
            img = self.image_seg if self.image_seg is not None else self.image_orig
            if img is not None:
                self._draw_image_on_canvas(img, self.canvas_seg, "seg")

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

        if which == "orig":
            self.tk_orig = tk_img
        else:
            self.tk_seg = tk_img

    # =====================================================
    # SEGMENTATION LOGIC
    # =====================================================
    def apply_segmentation(self):
        if self.image_orig is None or self.arr_orig is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
            return

        method = self.method_var.get()
        arr = self.arr_orig

        try:
            if method == "global":
                t = int(self.thresh_var.get())
                t = max(0, min(t, 255))
                seg = (arr >= t).astype(np.uint8) * 255

            elif method == "otsu":
                t = self._otsu_threshold(arr)
                seg = (arr >= t).astype(np.uint8) * 255
                # cập nhật label threshold để sinh viên thấy ngưỡng Otsu tìm được
                self.thresh_var.set(int(t))
                self.thresh_label.config(text=f"Otsu Threshold = {int(t)}")

            elif method == "adaptive":
                w = int(self.adapt_window_var.get())
                if w <= 1:
                    w = 3
                if w % 2 == 0:
                    w += 1
                self.adapt_window_var.set(w)

                C = int(self.adapt_C_var.get())
                seg = self._adaptive_mean_threshold(arr, w, C)

            elif method == "edge_sobel":
                t = int(self.thresh_var.get())
                t = max(0, min(t, 255))
                seg = self._sobel_edge_segmentation(arr, t)

            else:
                seg = arr.copy()

        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi phân đoạn ảnh:\n{e}")
            return

        self.arr_seg = seg
        self.image_seg = Image.fromarray(seg.astype(np.uint8))
        self._update_displays()

    # ---------------- Otsu Threshold --------------------
    def _otsu_threshold(self, arr: np.ndarray) -> int:
        """
        Otsu's method: tìm ngưỡng t tối ưu để tách foreground/background
        dựa trên histogram 256 mức xám.
        """
        hist, _ = np.histogram(arr.flatten(), bins=256, range=(0, 256))
        total = arr.size

        if total == 0:
            return 0

        prob = hist.astype(np.float64) / total
        omega = prob.cumsum()
        mu = (prob * np.arange(256)).cumsum()

        mu_t = mu[-1]

        # Tránh chia 0
        sigma_b2 = np.zeros(256, dtype=np.float64)
        mask = (omega > 0) & (omega < 1)
        sigma_b2[mask] = (
            (mu_t * omega[mask] - mu[mask]) ** 2 / (omega[mask] * (1.0 - omega[mask]))
        )

        t = int(np.argmax(sigma_b2))
        return t

    # ------------- Adaptive Mean Threshold --------------
    def _adaptive_mean_threshold(self, arr: np.ndarray, w: int, C: int) -> np.ndarray:
        """
        Adaptive mean thresholding:
            - với mỗi pixel, tính mean của lân cận w×w
            - nếu arr[i,j] >= mean - C => 255, else 0
        """
        pad = w // 2
        padded = np.pad(arr.astype(np.float32), pad, mode="reflect")
        H, W = arr.shape
        out = np.zeros_like(arr, dtype=np.uint8)

        for i in range(H):
            for j in range(W):
                window = padded[i:i + w, j:j + w]
                m = np.mean(window)
                out[i, j] = 255 if arr[i, j] >= (m - C) else 0

        return out

    # ------------- Edge-based (Sobel) -------------------
    def _sobel_edge_segmentation(self, arr: np.ndarray, t: int) -> np.ndarray:
        """
        Edge-based segmentation đơn giản:
            - Tính gradient bằng Sobel (Gx, Gy)
            - Tính magnitude ~ |Gx| + |Gy|
            - Ngưỡng magnitude để tạo bản đồ biên
        """
        # Sobel kernel
        Kx = np.array([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=np.float32)
        Ky = np.array([[-1, -2, -1],
                       [ 0,  0,  0],
                       [ 1,  2,  1]], dtype=np.float32)

        pad = 1
        padded = np.pad(arr.astype(np.float32), pad, mode="edge")
        H, W = arr.shape
        G = np.zeros_like(arr, dtype=np.float32)

        for i in range(H):
            for j in range(W):
                window = padded[i:i + 3, j:j + 3]
                gx = np.sum(window * Kx)
                gy = np.sum(window * Ky)
                # magnitude (dùng L1 cho nhanh)
                mag = abs(gx) + abs(gy)
                G[i, j] = mag

        # Chuẩn hoá 0–255
        G -= G.min()
        if G.max() > 0:
            G = G / G.max() * 255.0

        edges = (G >= t).astype(np.uint8) * 255
        return edges
