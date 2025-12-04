# modules/histogram_processing.py
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk


class HistogramProcessingFrame(ttk.Frame):
    """
    Màn hình mô-đun: Histogram Processing

    - Histogram Equalization (Cân bằng Histogram)
    - Histogram Matching (Biến đổi Histogram theo mẫu)
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # Ảnh nguồn (source), ảnh sau xử lý (processed), ảnh mẫu (reference)
        self.image_orig = None     # PIL Image (gốc)
        self.image_proc = None     # PIL Image (sau xử lý)
        self.image_ref = None      # PIL Image (ảnh mẫu cho matching)

        self.orig_tk = None        # PhotoImage hiển thị
        self.proc_tk = None

        self.orig_hist_arr = None  # np.ndarray gray (gốc)
        self.proc_hist_arr = None  # np.ndarray gray (processed)

        self.ref_path = None
        self.src_path = None

        # Kích thước canvas ảnh và histogram
        self.img_canvas_w = 520
        self.img_canvas_h = 260
        self.hist_canvas_w = 520
        self.hist_canvas_h = 120

        # Biến điều khiển
        self.op_var = tk.StringVar(value="equalization")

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
            text="Xử lý Histogram – Histogram Equalization & Matching",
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
            text="Thiết lập Histogram",
            style="Section.TLabelframe",
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        # Phải: ảnh + histogram (1 cột, 2 hàng)
        right_frame = ttk.Labelframe(
            main_frame,
            text="So sánh ảnh gốc / ảnh sau xử lý và Histogram",
            style="Section.TLabelframe",
        )
        right_frame.grid(row=0, column=1, sticky="nsew", pady=5)

        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=2)
        main_frame.grid_rowconfigure(0, weight=1)

        # ---------- LEFT: CONTROL ----------
        # Nút mở ảnh nguồn
        btn_open_src = ttk.Button(
            left_frame, text="Mở ảnh nguồn (Source)...", command=self.open_source_image
        )
        btn_open_src.pack(fill="x", padx=8, pady=(8, 4))

        # Nút mở ảnh mẫu (reference) – dùng cho Histogram Matching
        btn_open_ref = ttk.Button(
            left_frame, text="Mở ảnh mẫu (Reference)...", command=self.open_reference_image
        )
        btn_open_ref.pack(fill="x", padx=8, pady=(0, 6))

        # Tên file mẫu
        ttk.Label(
            left_frame, text="Ảnh mẫu (cho Matching):", style="Info.TLabel"
        ).pack(anchor="w", padx=8, pady=(2, 0))

        self.ref_name_var = tk.StringVar(value="(chưa chọn)")
        ttk.Label(
            left_frame,
            textvariable=self.ref_name_var,
            style="Info.TLabel",
            wraplength=260,
            justify="left",
        ).pack(fill="x", padx=8, pady=(0, 6))

        # Chọn phép xử lý
        ttk.Label(
            left_frame, text="Chọn phép xử lý Histogram:", style="Info.TLabel"
        ).pack(anchor="w", padx=8, pady=(4, 2))

        op_combo = ttk.Combobox(
            left_frame,
            textvariable=self.op_var,
            state="readonly",
            values=[
                "equalization",  # Histogram Equalization
                "matching",      # Histogram Matching
            ],
        )
        op_combo.pack(fill="x", padx=8)

        hint_label = ttk.Label(
            left_frame,
            text=(
                "equalization: Cân bằng Histogram\n"
                "matching: Biến đổi Histogram\n"
                "          theo ảnh mẫu."
            ),
            style="Info.TLabel",
            justify="left",
            wraplength=260,
        )
        hint_label.pack(fill="x", padx=8, pady=(4, 6))

        # Nút áp dụng & khôi phục
        buttons_frame = ttk.Frame(left_frame)
        buttons_frame.pack(fill="x", padx=8, pady=(4, 6))

        btn_apply = ttk.Button(
            buttons_frame,
            text="Áp dụng xử lý Histogram",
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
                "- So sánh histogram trước/sau\n"
                "  equalization.\n"
                "- Với matching, chọn ảnh mẫu\n"
                "  có độ tương phản khác để\n"
                "  minh họa lý thuyết."
            ),
            style="Info.TLabel",
            justify="left",
            wraplength=260,
        )
        note.pack(fill="x", padx=8, pady=(2, 8))

        # ---------- RIGHT: IMAGES + HISTOGRAM (1 cột, 2 hàng) ----------
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)
        right_frame.grid_rowconfigure(1, weight=1)

        # Hàng trên: ảnh gốc + histogram
        orig_block = ttk.Frame(right_frame)
        orig_block.grid(row=0, column=0, sticky="nsew", padx=5, pady=(5, 3))

        ttk.Label(orig_block, text="Ảnh gốc", style="Info.TLabel").pack(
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

        ttk.Label(orig_block, text="Histogram ảnh gốc", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(2, 0)
        )

        self.canvas_orig_hist = tk.Canvas(
            orig_block,
            width=self.hist_canvas_w,
            height=self.hist_canvas_h,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_orig_hist.pack(fill="x", expand=False, padx=2, pady=(0, 2))

        # Hàng dưới: ảnh sau xử lý + histogram
        proc_block = ttk.Frame(right_frame)
        proc_block.grid(row=1, column=0, sticky="nsew", padx=5, pady=(3, 5))

        ttk.Label(proc_block, text="Ảnh sau xử lý", style="Info.TLabel").pack(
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

        ttk.Label(proc_block, text="Histogram ảnh sau xử lý", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(2, 0)
        )

        self.canvas_proc_hist = tk.Canvas(
            proc_block,
            width=self.hist_canvas_w,
            height=self.hist_canvas_h,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_proc_hist.pack(fill="x", expand=False, padx=2, pady=(0, 2))

        # Khi canvas ảnh resize → scale lại ảnh
        self.canvas_orig_img.bind(
            "<Configure>", lambda e: self._redraw_image_canvas("orig")
        )
        self.canvas_proc_img.bind(
            "<Configure>", lambda e: self._redraw_image_canvas("proc")
        )
        # Khi canvas histogram resize → vẽ lại
        self.canvas_orig_hist.bind(
            "<Configure>", lambda e: self._redraw_hist_canvas("orig")
        )
        self.canvas_proc_hist.bind(
            "<Configure>", lambda e: self._redraw_hist_canvas("proc")
        )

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
            title="Chọn ảnh nguồn (Source)", filetypes=filetypes
        )
        if not filepath:
            return

        try:
            img = Image.open(filepath)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh:\n{e}")
            return

        # Chuẩn hóa sang grayscale cho module Histogram
        img_gray = img.convert("L")
        self.image_orig = img_gray
        self.image_proc = img_gray.copy()
        self.src_path = filepath

        # Lưu mảng gray để vẽ histogram
        self.orig_hist_arr = np.array(self.image_orig, dtype=np.uint8)
        self.proc_hist_arr = np.array(self.image_proc, dtype=np.uint8)

        self._update_all_displays()

    def open_reference_image(self):
        filetypes = [
            ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
            ("All files", "*.*"),
        ]
        filepath = filedialog.askopenfilename(
            title="Chọn ảnh mẫu (Reference) cho Histogram Matching",
            filetypes=filetypes,
        )
        if not filepath:
            return

        try:
            img = Image.open(filepath)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh mẫu:\n{e}")
            return

        self.image_ref = img.convert("L")
        self.ref_path = filepath
        self.ref_name_var.set(os.path.basename(filepath))

    def reset_processed(self):
        if self.image_orig is None:
            return
        self.image_proc = self.image_orig.copy()
        self.proc_hist_arr = np.array(self.image_proc, dtype=np.uint8)
        self._update_all_displays()

    # =====================================================
    # UPDATE DISPLAY
    # =====================================================
    def _update_all_displays(self):
        # Ảnh gốc và histogram
        if self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig_img, "orig")
            self.orig_hist_arr = np.array(self.image_orig, dtype=np.uint8)
            self._draw_hist_on_canvas(self.orig_hist_arr, self.canvas_orig_hist)

        # Ảnh processed và histogram
        if self.image_proc is not None:
            self._draw_image_on_canvas(self.image_proc, self.canvas_proc_img, "proc")
            self.proc_hist_arr = np.array(self.image_proc, dtype=np.uint8)
            self._draw_hist_on_canvas(self.proc_hist_arr, self.canvas_proc_hist)

    def _redraw_image_canvas(self, which: str):
        if which == "orig" and self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig_img, "orig")
        elif which == "proc" and self.image_proc is not None:
            self._draw_image_on_canvas(self.image_proc, self.canvas_proc_img, "proc")

    def _redraw_hist_canvas(self, which: str):
        if which == "orig" and self.orig_hist_arr is not None:
            self._draw_hist_on_canvas(self.orig_hist_arr, self.canvas_orig_hist)
        elif which == "proc" and self.proc_hist_arr is not None:
            self._draw_hist_on_canvas(self.proc_hist_arr, self.canvas_proc_hist)

    # =====================================================
    # DRAWING HELPERS
    # =====================================================
    def _draw_image_on_canvas(self, img: Image.Image, canvas: tk.Canvas, which: str):
        """Scale ảnh để fit canvas, vẽ từ (0,0)."""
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
        if which == "orig":
            self.orig_tk = tk_img
        else:
            self.proc_tk = tk_img

    def _draw_hist_on_canvas(self, arr: np.ndarray, canvas: tk.Canvas):
        """Vẽ histogram 256 mức xám lên canvas."""
        canvas.update_idletasks()
        w = canvas.winfo_width() or self.hist_canvas_w
        h = canvas.winfo_height() or self.hist_canvas_h

        canvas.delete("all")

        # Tính histogram
        hist, _ = np.histogram(arr.flatten(), bins=256, range=(0, 255))
        max_count = hist.max() if hist.max() > 0 else 1

        # Vẽ trục dưới
        canvas.create_line(0, h - 1, w, h - 1, fill="#000000")

        # Mỗi mức xám là một cột rất hẹp
        bar_width = max(1, w / 256.0)

        for i in range(256):
            x0 = int(i * bar_width)
            x1 = int((i + 1) * bar_width)
            # chiều cao thanh
            bar_h = int((hist[i] / max_count) * (h - 2))
            y0 = h - 1 - bar_h
            y1 = h - 1
            # vẽ dạng cột
            canvas.create_rectangle(x0, y0, x1, y1, outline="", fill="#5555aa")

    # =====================================================
    # OPERATIONS
    # =====================================================
    def apply_operation(self):
        if self.image_orig is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh nguồn trước.")
            return

        op = self.op_var.get()

        try:
            if op == "equalization":
                self.image_proc = self._hist_equalization(self.image_orig)
            elif op == "matching":
                if self.image_ref is None:
                    messagebox.showinfo(
                        "Thông báo",
                        "Vui lòng chọn ảnh mẫu (Reference) trước khi thực hiện Histogram Matching.",
                    )
                    return
                self.image_proc = self._hist_matching(self.image_orig, self.image_ref)
            else:
                messagebox.showinfo("Thông báo", "Phép Histogram chưa được hỗ trợ.")
                return
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi xử lý Histogram:\n{e}")
            return

        self.proc_hist_arr = np.array(self.image_proc, dtype=np.uint8)
        self._update_all_displays()

    def _hist_equalization(self, img: Image.Image) -> Image.Image:
        """
        Histogram Equalization chuẩn:
        - Tính histogram và CDF
        - Sử dụng CDF để ánh xạ mức xám.
        """
        arr = np.array(img.convert("L"), dtype=np.uint8)
        flat = arr.flatten()

        hist, bins = np.histogram(flat, bins=256, range=(0, 255))
        cdf = hist.cumsum().astype(np.float64)
        cdf_norm = cdf / cdf[-1]  # chuẩn hóa 0–1

        # Mapping: s = round(255 * CDF(r))
        mapping = np.floor(255 * cdf_norm + 0.5).astype(np.uint8)

        out_flat = mapping[flat]
        out = out_flat.reshape(arr.shape)
        return Image.fromarray(out)

    def _hist_matching(self, src_img: Image.Image, ref_img: Image.Image) -> Image.Image:
        """
        Histogram Matching:
        - src_img: ảnh nguồn
        - ref_img: ảnh mẫu
        - CDF của src match với CDF của ref.
        """
        src = np.array(src_img.convert("L"), dtype=np.uint8)
        ref = np.array(ref_img.convert("L"), dtype=np.uint8)

        # Histogram & CDF của nguồn
        src_hist, _ = np.histogram(src.flatten(), bins=256, range=(0, 255))
        src_cdf = src_hist.cumsum().astype(np.float64)
        src_cdf /= src_cdf[-1]

        # Histogram & CDF của mẫu
        ref_hist, _ = np.histogram(ref.flatten(), bins=256, range=(0, 255))
        ref_cdf = ref_hist.cumsum().astype(np.float64)
        ref_cdf /= ref_cdf[-1]

        # Với mỗi mức xám r trong nguồn, tìm mức z trong mẫu sao cho CDF gần nhau nhất
        mapping = np.zeros(256, dtype=np.uint8)
        for r in range(256):
            diff = np.abs(ref_cdf - src_cdf[r])
            z = diff.argmin()
            mapping[r] = z

        matched_flat = mapping[src.flatten()]
        matched = matched_flat.reshape(src.shape)
        return Image.fromarray(matched)
