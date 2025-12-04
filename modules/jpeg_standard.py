# modules/jpeg_standard.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk


class JPEGStandardFrame(ttk.Frame):
    """
    Màn hình mô-đun: JPEG Compression Standard (Minh hoạ đơn giản)

    Pipeline:
        - Ảnh grayscale, resize nhỏ (<= 256 px cạnh dài).
        - Pad kích thước về bội số của 8.
        - Chia khối 8×8.
        - DCT 2D (type-II) từng khối, với shift -128 theo chuẩn JPEG.
        - Lượng tử hoá với ma trận Q50 và hệ số quality (1–100).
        - Giải lượng tử, IDCT, cộng +128, clip 0–255.
        → ảnh tái tạo (lossy).

    Giao diện:
        - Bên trái: chọn ảnh, chọn Quality, thực hiện nén, hiển thị thông tin.
        - Bên phải: ảnh gốc & ảnh sau nén JPEG.
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # Ảnh gốc & JPEG-reconstructed (PIL Image, grayscale)
        self.image_orig = None
        self.image_jpeg = None

        # Mảng numpy
        self.arr_orig = None
        self.arr_jpeg = None

        # PhotoImage
        self.tk_orig = None
        self.tk_jpeg = None

        # Canvas size
        self.canvas_w = 260
        self.canvas_h = 260

        # Quality (1–100)
        self.quality_var = tk.IntVar(value=50)
        self.info_var = tk.StringVar(
            value="Chưa có ảnh.\nVui lòng mở ảnh và chọn Quality."
        )

        # Precompute DCT matrix for 8×8
        self._C8 = self._build_dct_matrix(8)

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
            width=18,
        )
        back_btn.pack(side="left")

        title_label = ttk.Label(
            header_frame,
            text="Chuẩn JPEG – DCT, Lượng tử hoá & Tái tạo ảnh",
            style="Header.TLabel",
            justify="left",
        )
        title_label.pack(side="left", padx=(10, 0))

        # ---------- MAIN LAYOUT ----------
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True)

        left_frame = ttk.Labelframe(
            main_frame,
            text="Thiết lập JPEG Compression",
            style="Section.TLabelframe",
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        right_frame = ttk.Labelframe(
            main_frame,
            text="Ảnh gốc & Ảnh sau nén JPEG (reconstructed)",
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
            text="JPEG demo: chỉ dùng kênh grayscale (luminance).",
            style="Info.TLabel",
            wraplength=260,
            justify="left",
        ).pack(fill="x", padx=8, pady=(0, 6))

        # Quality
        ttk.Label(
            left_frame,
            text="Chọn Quality (1 – 100):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(6, 2))

        q_scale = ttk.Scale(
            left_frame,
            from_=1,
            to=100,
            orient="horizontal",
            command=self._on_quality_changed,
        )
        q_scale.set(self.quality_var.get())
        q_scale.pack(fill="x", padx=8, pady=(0, 2))

        self.quality_label = ttk.Label(
            left_frame,
            text=f"Quality = {self.quality_var.get()} (50 = chuẩn)",
            style="Info.TLabel",
        )
        self.quality_label.pack(anchor="e", padx=8, pady=(0, 6))

        ttk.Label(
            left_frame,
            text=(
                "Gợi ý:\n"
                "- Quality cao → ít lượng tử hoá → ảnh gần gốc, ít mất mát.\n"
                "- Quality thấp → lượng tử mạnh → nhiều hệ số DCT = 0,\n"
                "  ảnh mờ/blocky hơn nhưng nén tốt hơn."
            ),
            style="Info.TLabel",
            wraplength=260,
            justify="left",
        ).pack(fill="x", padx=8, pady=(0, 8))

        btn_encode = ttk.Button(
            left_frame,
            text="Thực hiện nén theo chuẩn JPEG (demo)",
            command=self.apply_jpeg_compression,
        )
        btn_encode.pack(fill="x", padx=8, pady=(4, 2))

        btn_reset = ttk.Button(
            left_frame,
            text="Khôi phục về ảnh gốc",
            command=self.reset_jpeg,
        )
        btn_reset.pack(fill="x", padx=8, pady=(0, 8))

        ttk.Label(
            left_frame,
            text="Thông tin:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(4, 0))

        ttk.Label(
            left_frame,
            textvariable=self.info_var,
            style="Info.TLabel",
            wraplength=260,
            justify="left",
        ).pack(fill="x", padx=8, pady=(0, 8))

        # ---------- RIGHT: DISPLAY ----------
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)
        right_frame.grid_rowconfigure(1, weight=1)

        # Ảnh gốc
        orig_frame = ttk.Frame(right_frame)
        orig_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=(5, 3))

        ttk.Label(orig_frame, text="Ảnh gốc (Grayscale)", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )

        self.canvas_orig = tk.Canvas(
            orig_frame,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_orig.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Ảnh JPEG reconstructed
        jpeg_frame = ttk.Frame(right_frame)
        jpeg_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=(3, 5))

        ttk.Label(
            jpeg_frame, text="Ảnh tái tạo sau JPEG (reconstructed)", style="Info.TLabel"
        ).pack(anchor="w", padx=2, pady=(0, 2))

        self.canvas_jpeg = tk.Canvas(
            jpeg_frame,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_jpeg.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Bind resize
        self.canvas_orig.bind(
            "<Configure>", lambda e: self._redraw_canvas("orig")
        )
        self.canvas_jpeg.bind(
            "<Configure>", lambda e: self._redraw_canvas("jpeg")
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
    def _on_quality_changed(self, value):
        try:
            v = int(float(value))
        except ValueError:
            v = self.quality_var.get()
        v = max(1, min(v, 100))
        self.quality_var.set(v)
        if hasattr(self, "quality_label"):
            self.quality_label.config(
                text=f"Quality = {v} (50 = chuẩn)"
            )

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
        self.arr_orig = np.array(img_gray, dtype=np.uint8)
        self.image_jpeg = None
        self.arr_jpeg = None

        H, W = self.arr_orig.shape
        self.info_var.set(
            f"Kích thước ảnh gốc: {W}×{H} px.\n"
            f"Không nén (8-bit/pixel): {W*H*8} bit.\n"
            f"Chuẩn bị nén bằng DCT 8×8 + lượng tử hoá."
        )

        self._update_displays()

    def reset_jpeg(self):
        if self.image_orig is None:
            return
        self.image_jpeg = None
        self.arr_jpeg = None

        H, W = self.arr_orig.shape
        self.info_var.set(
            f"Kích thước ảnh gốc: {W}×{H} px.\n"
            f"Không nén (8-bit/pixel): {W*H*8} bit.\n"
            f"Chưa áp dụng nén JPEG demo."
        )

        self._update_displays()

    # =====================================================
    # DISPLAY
    # =====================================================
    def _update_displays(self):
        if self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig, "orig")

        if self.image_jpeg is not None:
            self._draw_image_on_canvas(self.image_jpeg, self.canvas_jpeg, "jpeg")
        else:
            if self.image_orig is not None:
                self._draw_image_on_canvas(self.image_orig, self.canvas_jpeg, "jpeg")

    def _redraw_canvas(self, which: str):
        if which == "orig" and self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig, "orig")
        elif which == "jpeg":
            img = self.image_jpeg if self.image_jpeg is not None else self.image_orig
            if img is not None:
                self._draw_image_on_canvas(img, self.canvas_jpeg, "jpeg")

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
            self.tk_jpeg = tk_img

    # =====================================================
    # JPEG PIPELINE
    # =====================================================
    def apply_jpeg_compression(self):
        if self.image_orig is None or self.arr_orig is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
            return

        q = int(self.quality_var.get())
        q = max(1, min(q, 100))
        self.quality_var.set(q)

        # Ảnh gốc
        arr = self.arr_orig.astype(np.float32)

        # Pad đến bội số của 8
        H, W = arr.shape
        H8 = (H + 7) // 8 * 8
        W8 = (W + 7) // 8 * 8
        pad_h = H8 - H
        pad_w = W8 - W

        padded = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")

        # Shift -128 theo chuẩn JPEG
        padded_shift = padded - 128.0

        # Lấy Q matrix theo quality
        Q = self._build_quant_matrix(q)

        # DCT + Quantize + Dequantize + IDCT block 8×8
        C = self._C8
        CT = self._C8.T

        coeff = np.zeros_like(padded_shift)
        recon = np.zeros_like(padded_shift)

        nonzero_before = 0
        nonzero_after = 0
        total_coeff = 0

        for i in range(0, H8, 8):
            for j in range(0, W8, 8):
                block = padded_shift[i:i+8, j:j+8]

                # DCT 2D
                dct_block = C @ block @ CT

                # Đếm hệ số khác 0 trước lượng tử (thực tế tất cả khác 0)
                nonzero_before += np.count_nonzero(np.round(dct_block))
                total_coeff += 64

                # Quantization
                q_block = np.round(dct_block / Q)

                # Đếm hệ số khác 0 sau lượng tử (đại diện mức nén)
                nonzero_after += np.count_nonzero(q_block)

                # Dequantization
                dq_block = q_block * Q

                # IDCT 2D
                rec_block = CT @ dq_block @ C

                coeff[i:i+8, j:j+8] = dct_block
                recon[i:i+8, j:j+8] = rec_block

        # Cộng +128, cắt pad
        recon = recon + 128.0
        recon = np.clip(recon, 0, 255)
        recon = recon[:H, :W].astype(np.uint8)

        self.arr_jpeg = recon
        self.image_jpeg = Image.fromarray(recon)

        # Thông tin sparsity
        if total_coeff == 0:
            sparsity = 0.0
        else:
            sparsity = 100.0 * nonzero_after / total_coeff

        approx_ratio = (
            (nonzero_after + 1e-9) / (nonzero_before + 1e-9)
            if nonzero_before > 0 else 1.0
        )

        self.info_var.set(
            f"Kích thước ảnh gốc: {W}×{H} px.\n"
            f"Số khối 8×8: {(H8//8) * (W8//8)} khối.\n"
            f"Tổng hệ số DCT: {total_coeff}.\n"
            f"Hệ số ≠ 0 sau lượng tử: {nonzero_after} "
            f"({sparsity:.1f}% số hệ số).\n"
            f"Tỉ lệ sparsity (sau/before) ≈ {approx_ratio:.2f}.\n"
            f"Quality = {q}: chất lượng cao → nhiều hệ số ≠ 0; "
            f"quality thấp → ít hệ số ≠ 0 hơn, nén tốt hơn nhưng mất mát nhiều."
        )

        self._update_displays()

    # ----------------- DCT UTILS -------------------------
    def _build_dct_matrix(self, N: int) -> np.ndarray:
        """
        Tạo ma trận DCT-II kích thước N×N.
        C[u, x] = alpha(u) * cos[(pi*(2x+1)*u)/(2N)]
        alpha(0) = sqrt(1/N), alpha(u>0) = sqrt(2/N)
        """
        C = np.zeros((N, N), dtype=np.float32)
        factor = np.pi / (2.0 * N)
        for u in range(N):
            alpha = np.sqrt(1.0 / N) if u == 0 else np.sqrt(2.0 / N)
            for x in range(N):
                C[u, x] = alpha * np.cos((2 * x + 1) * u * factor)
        return C

    def _build_quant_matrix(self, quality: int) -> np.ndarray:
        """
        Luminance quantization matrix Q50 chuẩn, scale theo quality.
        Công thức scale (chuẩn JPEG):
            nếu quality < 50: S = 5000 / quality
            nếu quality ≥ 50: S = 200 - 2*quality
            Q' = floor((Q50 * S + 50) / 100)
        """
        Q50 = np.array(
            [
                [16, 11, 10, 16, 24, 40, 51, 61],
                [12, 12, 14, 19, 26, 58, 60, 55],
                [14, 13, 16, 24, 40, 57, 69, 56],
                [14, 17, 22, 29, 51, 87, 80, 62],
                [18, 22, 37, 56, 68, 109, 103, 77],
                [24, 35, 55, 64, 81, 104, 113, 92],
                [49, 64, 78, 87, 103, 121, 120, 101],
                [72, 92, 95, 98, 112, 100, 103, 99],
            ],
            dtype=np.float32,
        )

        q = max(1, min(quality, 100))
        if q < 50:
            S = 5000.0 / q
        else:
            S = 200.0 - 2.0 * q

        Q = np.floor((Q50 * S + 50.0) / 100.0)
        Q[Q < 1] = 1
        Q[Q > 255] = 255
        return Q.astype(np.float32)
