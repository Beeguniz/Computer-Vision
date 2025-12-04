# modules/image_compression.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import heapq
import numpy as np
from PIL import Image, ImageTk


class ImageCompressionFrame(ttk.Frame):
    """
    Màn hình mô-đun: Image Compression (Huffman & RLC)

    - Mở ảnh (grayscale, resize về kích thước vừa phải).
    - Chọn kiểu nén:
        + Huffman Coding
        + Run-Length Coding (RLC)
    - Thực hiện nén, thống kê kích thước trước/sau, tỉ lệ nén.
    - Giải nén lại và hiển thị ảnh giải nén để minh họa nén không mất dữ liệu.
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # Ảnh gốc / giải nén (PIL Image, gray)
        self.image_orig = None
        self.image_decoded = None

        # Mảng numpy gốc / giải nén
        self.arr_orig = None        # uint8
        self.arr_decoded = None     # uint8

        # PhotoImage
        self.tk_orig = None
        self.tk_decoded = None

        # Canvas size
        self.canvas_w = 260
        self.canvas_h = 260

        # Kiểu nén: "huffman" / "rlc"
        self.method_var = tk.StringVar(value="huffman")

        # Thông tin thống kê hiển thị
        self.info_var = tk.StringVar(
            value="Chưa có ảnh.\nVui lòng chọn ảnh và phương pháp nén."
        )

        # Biến nội bộ cho Huffman
        self._huffman_root = None
        self._huffman_codes = None

        # Biến nội bộ cho RLC
        self._rlc_runs = None  # list[(value, count)]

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
            text="Nén ảnh – Huffman Coding & Run-Length Coding (RLC)",
            style="Header.TLabel",
            justify="left",
        )
        title_label.pack(side="left", padx=(10, 0))

        # ---------- MAIN LAYOUT ----------
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True)

        left_frame = ttk.Labelframe(
            main_frame,
            text="Thiết lập Nén Ảnh",
            style="Section.TLabelframe",
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        right_frame = ttk.Labelframe(
            main_frame,
            text="Ảnh gốc / Ảnh giải nén & Thống kê",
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
            text="Chọn phương pháp nén:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(6, 2))

        rb_huff = ttk.Radiobutton(
            left_frame,
            text="Huffman Coding",
            value="huffman",
            variable=self.method_var,
        )
        rb_huff.pack(anchor="w", padx=18)

        rb_rlc = ttk.Radiobutton(
            left_frame,
            text="Run-Length Coding (RLC)",
            value="rlc",
            variable=self.method_var,
        )
        rb_rlc.pack(anchor="w", padx=18, pady=(0, 4))

        hint_label = ttk.Label(
            left_frame,
            text=(
                "Gợi ý sử dụng trong bài lab:\n"
                "- Huffman: tối ưu mã hoá theo tần suất\n"
                "  xuất hiện mức xám.\n"
                "- RLC: hiệu quả với vùng ảnh lớn\n"
                "  có nhiều pixel lặp (background,\n"
                "  binary image...)."
            ),
            style="Info.TLabel",
            wraplength=260,
            justify="left",
        )
        hint_label.pack(fill="x", padx=8, pady=(4, 8))

        btn_compress = ttk.Button(
            left_frame,
            text="Thực hiện nén & giải nén",
            command=self.compress_and_decompress,
        )
        btn_compress.pack(fill="x", padx=8, pady=(4, 2))

        btn_reset = ttk.Button(
            left_frame,
            text="Khôi phục",
            command=self.reset_decoded,
        )
        btn_reset.pack(fill="x", padx=8, pady=(0, 8))

        ttk.Label(
            left_frame,
            text="Thông tin nén:",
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
        right_frame.grid_columnconfigure(1, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)

        # Ảnh gốc
        orig_frame = ttk.Frame(right_frame)
        orig_frame.grid(row=0, column=0, sticky="nsew", padx=(5, 2), pady=5)

        ttk.Label(orig_frame, text="Ảnh gốc", style="Info.TLabel").pack(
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

        # Ảnh giải nén
        dec_frame = ttk.Frame(right_frame)
        dec_frame.grid(row=0, column=1, sticky="nsew", padx=(2, 5), pady=5)

        ttk.Label(dec_frame, text="Ảnh sau giải nén", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )

        self.canvas_dec = tk.Canvas(
            dec_frame,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_dec.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        # Bind resize
        self.canvas_orig.bind(
            "<Configure>", lambda e: self._redraw_canvas("orig")
        )
        self.canvas_dec.bind(
            "<Configure>", lambda e: self._redraw_canvas("dec")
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

        # Chuyển grayscale, giới hạn kích thước để demo nén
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
        self.image_decoded = None
        self.arr_decoded = None

        N = self.arr_orig.size
        self.info_var.set(
            f"Ảnh gốc: {img_gray.size[0]}x{img_gray.size[1]} px = {N} pixel.\n"
            f"Kích thước không nén (giả sử 8-bit/pixel): {N*8} bit."
        )

        self._update_displays()

    def reset_decoded(self):
        if self.image_orig is None:
            return
        self.image_decoded = None
        self.arr_decoded = None
        N = self.arr_orig.size
        self.info_var.set(
            f"Ảnh gốc: {self.image_orig.size[0]}x{self.image_orig.size[1]} px = {N} pixel.\n"
            f"Kích thước không nén (8-bit/pixel): {N*8} bit.\n"
            f"Chưa áp dụng nén."
        )
        self._update_displays()

    # =====================================================
    # UPDATE DISPLAY
    # =====================================================
    def _update_displays(self):
        if self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig, "orig")

        if self.image_decoded is not None:
            self._draw_image_on_canvas(self.image_decoded, self.canvas_dec, "dec")
        else:
            # Nếu chưa giải nén, hiển thị giống ảnh gốc
            if self.image_orig is not None:
                self._draw_image_on_canvas(self.image_orig, self.canvas_dec, "dec")

    def _redraw_canvas(self, which: str):
        if which == "orig" and self.image_orig is not None:
            self._draw_image_on_canvas(self.image_orig, self.canvas_orig, "orig")
        elif which == "dec":
            img = self.image_decoded if self.image_decoded is not None else self.image_orig
            if img is not None:
                self._draw_image_on_canvas(img, self.canvas_dec, "dec")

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
            self.tk_decoded = tk_img

    # =====================================================
    # COMPRESS / DECOMPRESS
    # =====================================================
    def compress_and_decompress(self):
        if self.image_orig is None or self.arr_orig is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở ảnh trước.")
            return

        method = self.method_var.get()
        flat = self.arr_orig.flatten()
        N = flat.size
        uncompressed_bits = N * 8  # 8 bit/pixel

        if method == "huffman":
            try:
                (
                    compressed_bits,
                    decoded_arr,
                    extra_info,
                ) = self._compress_decompress_huffman(flat)
            except Exception as e:
                messagebox.showerror("Lỗi", f"Lỗi Huffman Coding:\n{e}")
                return

        elif method == "rlc":
            try:
                (
                    compressed_bits,
                    decoded_arr,
                    extra_info,
                ) = self._compress_decompress_rlc(flat)
            except Exception as e:
                messagebox.showerror("Lỗi", f"Lỗi Run-Length Coding:\n{e}")
                return
        else:
            messagebox.showinfo("Thông báo", "Phương pháp nén chưa hỗ trợ.")
            return

        # Tính tỉ lệ nén
        ratio = uncompressed_bits / compressed_bits if compressed_bits > 0 else 0.0

        # Kiểm tra khôi phục đúng không
        ok = decoded_arr.size == flat.size and np.array_equal(decoded_arr, flat)

        status_str = (
            f"Phương pháp: {method.upper()}.\n"
            f"Số pixel: {N}.\n"
            f"Kích thước không nén: {uncompressed_bits} bit.\n"
            f"Kích thước sau nén (xấp xỉ): {compressed_bits:.0f} bit.\n"
            f"Tỉ lệ nén ≈ {ratio:.2f} lần.\n"
            f"Khôi phục đúng ảnh gốc: {'Có' if ok else 'KHÔNG!'}\n"
        )
        if extra_info:
            status_str += extra_info

        self.info_var.set(status_str)

        # Lưu lại ảnh giải nén để hiển thị
        decoded_img = decoded_arr.reshape(self.arr_orig.shape).astype(np.uint8)
        self.arr_decoded = decoded_arr
        self.image_decoded = Image.fromarray(decoded_img)

        self._update_displays()

    # ----------------- HUFFMAN ---------------------------
    class _HuffNode:
        def __init__(self, freq, symbol=None, left=None, right=None):
            self.freq = freq
            self.symbol = symbol
            self.left = left
            self.right = right

        def __lt__(self, other):
            # để heapq so sánh
            return self.freq < other.freq

    def _build_huffman_tree(self, flat: np.ndarray):
        # tính tần suất
        freqs = np.bincount(flat, minlength=256)  # 0–255
        heap = []

        for sym in range(256):
            if freqs[sym] > 0:
                node = self._HuffNode(freqs[sym], symbol=sym)
                heapq.heappush(heap, node)

        if len(heap) == 0:
            return None, freqs

        # trường hợp chỉ có 1 mức xám
        if len(heap) == 1:
            # tạo thêm node giả để cây có chiều sâu >= 1
            single = heapq.heappop(heap)
            dummy = self._HuffNode(freq=0, symbol=None, left=single, right=None)
            return dummy, freqs

        while len(heap) > 1:
            n1 = heapq.heappop(heap)
            n2 = heapq.heappop(heap)
            merged = self._HuffNode(
                n1.freq + n2.freq, symbol=None, left=n1, right=n2
            )
            heapq.heappush(heap, merged)

        root = heapq.heappop(heap)
        return root, freqs

    def _build_huffman_codes(self, root):
        codes = {}

        def dfs(node, prefix: str):
            if node is None:
                return
            if node.symbol is not None:
                # lá
                codes[node.symbol] = prefix if prefix != "" else "0"
                return
            dfs(node.left, prefix + "0")
            dfs(node.right, prefix + "1")

        dfs(root, "")
        return codes

    def _compress_decompress_huffman(self, flat: np.ndarray):
        """
        Nén & giải nén bằng Huffman.
        Trả về:
          - compressed_bits (float),
          - decoded_flat (np.ndarray),
          - extra_info (str)
        """
        root, freqs = self._build_huffman_tree(flat)
        if root is None:
            raise ValueError("Ảnh không có dữ liệu hợp lệ.")

        codes = self._build_huffman_codes(root)

        # Độ dài bit cho mỗi ký tự
        bit_len_per_symbol = {sym: len(code) for sym, code in codes.items()}

        # Tính số bit nén
        compressed_bits = 0.0
        for sym, freq in enumerate(freqs):
            if freq > 0:
                compressed_bits += freq * bit_len_per_symbol.get(sym, 0)

        # Mã hóa thành chuỗi bit (demo, không pack thành bytes thực)
        bitstream = "".join(codes[int(sym)] for sym in flat)

        # Giải mã lại
        decoded = []
        node = root
        for b in bitstream:
            if b == "0":
                node = node.left
            else:
                node = node.right

            if node is None:
                raise ValueError("Lỗi giải mã Huffman: gặp node None.")

            if node.symbol is not None:
                decoded.append(node.symbol)
                node = root

        decoded_flat = np.array(decoded, dtype=np.uint8)

        avg_len = compressed_bits / flat.size if flat.size > 0 else 0.0
        extra_info = (
            f"\nHuffman: số mức xám xuất hiện: {(freqs > 0).sum()}.\n"
            f"Độ dài mã trung bình: {avg_len:.2f} bit/symbol."
        )

        # Lưu lại cho tham khảo
        self._huffman_root = root
        self._huffman_codes = codes

        return compressed_bits, decoded_flat, extra_info

    # ----------------- RUN-LENGTH CODING -----------------
    def _encode_rlc(self, flat: np.ndarray):
        """
        RLC đơn giản: chạy theo 1D, tạo (value, count).
        Để đơn giản trong demo, giả sử count lưu được bằng 8 bit (0–255).
        Nếu run dài hơn 255, tách thành nhiều run.
        """
        runs = []
        if flat.size == 0:
            return runs

        prev = flat[0]
        count = 1

        for x in flat[1:]:
            if x == prev and count < 255:
                count += 1
            else:
                runs.append((int(prev), int(count)))
                prev = x
                count = 1

        runs.append((int(prev), int(count)))
        return runs

    def _decode_rlc(self, runs):
        """
        Giải mã RLC về 1D array.
        """
        values = []
        for v, c in runs:
            values.extend([v] * c)
        return np.array(values, dtype=np.uint8)

    def _compress_decompress_rlc(self, flat: np.ndarray):
        """
        Nén & giải nén bằng Run-Length Coding.

        Giả sử:
          - Mỗi value (pixel) mã hóa 8 bit
          - Mỗi count mã hóa 8 bit
        => Mỗi run ~ 16 bit.
        """
        runs = self._encode_rlc(flat)
        self._rlc_runs = runs

        # tính số bit nén xấp xỉ
        # mỗi run có (value, count) => 2 byte => 16 bit
        compressed_bits = len(runs) * 16

        decoded_flat = self._decode_rlc(runs)

        avg_run_len = flat.size / len(runs) if len(runs) > 0 else 0.0
        extra_info = (
            f"\nRLC: số run = {len(runs)}, "
            f"độ dài run trung bình ≈ {avg_run_len:.2f} pixel/run."
        )

        return compressed_bits, decoded_flat, extra_info
