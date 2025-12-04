# modules/digital_fundamentals.py
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk


class DigitalFundamentalsFrame(ttk.Frame):
    """
    Màn hình mô-đun: Cơ sở xử lý ảnh số (Digital Imaging Fundamentals)

    - Mở ảnh
    - Hiển thị ảnh (thu nhỏ vừa khung)
    - Hiển thị thông tin cơ bản
    - Hiển thị tọa độ & giá trị pixel khi di chuột lên ảnh
    - Nút 'Quay lại Trang chủ'
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=10)
        self.on_back = on_back

        # Ảnh
        self.image = None              # Ảnh gốc (PIL)
        self.display_image = None      # Ảnh hiển thị (PIL, đã resize)
        self.display_image_tk = None   # Ảnh cho Tkinter
        self.image_path = None

        # Tỉ lệ scale từ ảnh hiển thị -> ảnh gốc
        self.scale_x = 1.0
        self.scale_y = 1.0

        # Kích thước canvas “nominal”
        self.canvas_width = 650
        self.canvas_height = 350

        self._build_ui()

    # ================== UI ==================
    def _build_ui(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 11, "bold"))
        style.configure("Info.TLabel", font=("Segoe UI", 10))

        # HEADER: nút quay lại + tiêu đề
        header_frame = ttk.Frame(self)
        header_frame.pack(fill="x", pady=(0, 8))

        back_btn = ttk.Button(
            header_frame,
            text="◀ Quay lại Trang chủ",
            command=self._on_back_clicked
        )
        back_btn.pack(side="left")

        title_label = ttk.Label(
            header_frame,
            text="Cơ sở xử lý ảnh số\nDigital Imaging Fundamentals",
            style="Header.TLabel",
            justify="left"
        )
        title_label.pack(side="left", padx=(15, 0))

        # KHUNG CHÍNH: trái (ảnh) – phải (info)
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True)

        left_frame = ttk.Labelframe(
            main_frame, text="Ảnh và minh họa pixel", style="Section.TLabelframe"
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=5)

        right_frame = ttk.Labelframe(
            main_frame, text="Thông tin ảnh số", style="Section.TLabelframe"
        )
        right_frame.grid(row=0, column=1, sticky="nsew", pady=5)

        main_frame.grid_columnconfigure(0, weight=3)
        main_frame.grid_columnconfigure(1, weight=2)
        main_frame.grid_rowconfigure(0, weight=1)

        # --------- CỘT TRÁI: ảnh & pixel ----------
        button_bar = ttk.Frame(left_frame)
        button_bar.pack(fill="x", pady=(5, 5), padx=5)

        btn_open = ttk.Button(button_bar, text="Mở ảnh...", command=self.open_image)
        btn_open.pack(side="left", padx=(0, 5))

        btn_to_gray = ttk.Button(
            button_bar,
            text="Chuyển sang mức xám (minh họa)",
            command=self.convert_to_gray_preview,
        )
        btn_to_gray.pack(side="left", padx=(0, 5))

        # Canvas: vẽ ảnh từ (0,0), không căn giữa cho đỡ rắc rối
        self.canvas = tk.Canvas(
            left_frame,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas.pack(fill="both", expand=True, padx=5, pady=(0, 5))

        # Theo dõi chuyển động chuột
        self.canvas.bind("<Motion>", self._on_mouse_move)

        # Thanh trạng thái pixel
        self.pixel_info_var = tk.StringVar()
        self.pixel_info_var.set("Di chuột lên ảnh để xem tọa độ và giá trị pixel...")

        pixel_label = tk.Label(
            left_frame,
            textvariable=self.pixel_info_var,
            font=("Consolas", 10),
            fg="#ffffff",
            bg="#333333",
            anchor="w",
        )
        pixel_label.pack(fill="x", padx=5, pady=(0, 5))

        # --------- CỘT PHẢI: thông tin ảnh ----------
        info_frame = ttk.Frame(right_frame, padding=5)
        info_frame.pack(fill="both", expand=True)

        ttk.Label(info_frame, text="Tên file:", style="Info.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.filename_var = tk.StringVar(value="(chưa mở ảnh)")
        ttk.Label(info_frame, textvariable=self.filename_var, style="Info.TLabel").grid(
            row=0, column=1, sticky="w"
        )

        ttk.Label(info_frame, text="Đường dẫn:", style="Info.TLabel").grid(
            row=1, column=0, sticky="w"
        )
        self.path_var = tk.StringVar(value="-")
        ttk.Label(
            info_frame,
            textvariable=self.path_var,
            style="Info.TLabel",
            wraplength=280,
            justify="left",
        ).grid(row=1, column=1, sticky="w")

        ttk.Label(info_frame, text="Kích thước (width × height):", style="Info.TLabel").grid(
            row=2, column=0, sticky="w", pady=(10, 0)
        )
        self.size_var = tk.StringVar(value="-")
        ttk.Label(info_frame, textvariable=self.size_var, style="Info.TLabel").grid(
            row=2, column=1, sticky="w", pady=(10, 0)
        )

        ttk.Label(info_frame, text="Tổng số pixel:", style="Info.TLabel").grid(
            row=3, column=0, sticky="w"
        )
        self.num_pixel_var = tk.StringVar(value="-")
        ttk.Label(info_frame, textvariable=self.num_pixel_var, style="Info.TLabel").grid(
            row=3, column=1, sticky="w"
        )

        ttk.Label(info_frame, text="Chế độ/kênh màu:", style="Info.TLabel").grid(
            row=4, column=0, sticky="w", pady=(10, 0)
        )
        self.mode_var = tk.StringVar(value="-")
        ttk.Label(info_frame, textvariable=self.mode_var, style="Info.TLabel").grid(
            row=4, column=1, sticky="w", pady=(10, 0)
        )

        ttk.Label(info_frame, text="Bit sâu (bit depth):", style="Info.TLabel").grid(
            row=5, column=0, sticky="w"
        )
        self.bit_depth_var = tk.StringVar(value="-")
        ttk.Label(info_frame, textvariable=self.bit_depth_var, style="Info.TLabel").grid(
            row=5, column=1, sticky="w"
        )

        ttk.Label(info_frame, text="Dung lượng file:", style="Info.TLabel").grid(
            row=6, column=0, sticky="w", pady=(10, 0)
        )
        self.file_size_var = tk.StringVar(value="-")
        ttk.Label(info_frame, textvariable=self.file_size_var, style="Info.TLabel").grid(
            row=6, column=1, sticky="w", pady=(10, 0)
        )

        hint_text = (
            "Gợi ý giảng dạy:\n"
            "- Ảnh số là ma trận các pixel.\n"
            "- Tọa độ pixel: (x, y) theo hệ trục màn hình.\n"
            "- Giá trị pixel: R, G, B (0–255) hoặc mức xám."
        )
        ttk.Label(
            info_frame,
            text=hint_text,
            style="Info.TLabel",
            justify="left",
            wraplength=280,
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=(15, 0))

        info_frame.grid_columnconfigure(1, weight=1)

    # ================== QUAY LẠI ==================
    def _on_back_clicked(self):
        if callable(self.on_back):
            self.on_back()

    # ================== MỞ ẢNH ==================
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

        self.image = img
        self.image_path = filepath

        self._update_image_info()
        self._show_image_on_canvas(self.image)

    def _update_image_info(self):
        if self.image is None or self.image_path is None:
            return

        filename = os.path.basename(self.image_path)
        self.filename_var.set(filename)

        self.path_var.set(self.image_path)

        w, h = self.image.size
        self.size_var.set(f"{w} × {h} (pixel)")

        num_pixel = w * h
        self.num_pixel_var.set(f"{num_pixel:,}")

        mode = self.image.mode
        self.mode_var.set(mode)

        bit_depth = self._estimate_bit_depth(mode)
        self.bit_depth_var.set(f"{bit_depth} bits/pixel (ước lượng)")

        try:
            file_size_bytes = os.path.getsize(self.image_path)
            self.file_size_var.set(f"{file_size_bytes/1024:.1f} KB")
        except OSError:
            self.file_size_var.set("Không đọc được")

    @staticmethod
    def _estimate_bit_depth(mode: str) -> int:
        if mode == "1":
            return 1
        if mode in ("L", "P"):
            return 8
        if mode == "RGB":
            return 24
        if mode in ("RGBA", "CMYK"):
            return 32
        return 8

    # ================== HIỂN THỊ ẢNH ==================
    def _show_image_on_canvas(self, img: Image.Image):
        if img is None:
            return

        # Lấy kích thước canvas thực tế (sau khi pack)
        self.canvas.update_idletasks()
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()

        img_w, img_h = img.size

        scale = min(canvas_w / img_w, canvas_h / img_h, 1.0)
        display_w = int(img_w * scale)
        display_h = int(img_h * scale)

        if display_w <= 0 or display_h <= 0:
            return

        self.scale_x = img_w / display_w
        self.scale_y = img_h / display_h

        # Resize cho hiển thị
        self.display_image = img.resize((display_w, display_h), Image.BILINEAR)
        self.display_image_tk = ImageTk.PhotoImage(self.display_image)

        # Xóa canvas & vẽ ảnh từ (0,0) – KHÔNG căn giữa để mapping đơn giản
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.display_image_tk)

    # ================== GRAY DEMO ==================
    def convert_to_gray_preview(self):
        if self.image is None:
            messagebox.showinfo("Thông báo", "Vui lòng mở một ảnh trước.")
            return

        gray = self.image.convert("L")
        self.image = gray
        self._update_image_info()
        self._show_image_on_canvas(self.image)

    # ================== MOUSE MOVE – PIXEL INFO ==================
    def _on_mouse_move(self, event):
        """
        - Ảnh hiển thị bắt đầu từ (0,0) trên canvas.
        - Tọa độ trong ảnh hiển thị = (event.x, event.y).
        - Map sang ảnh gốc bằng scale_x, scale_y.
        """
        if self.image is None or self.display_image is None:
            self.pixel_info_var.set(
                "Di chuột lên ảnh để xem tọa độ và giá trị pixel..."
            )
            return

        disp_w, disp_h = self.display_image.size

        x_disp = event.x
        y_disp = event.y

        # Nếu chuột nằm ngoài vùng ảnh hiển thị
        if not (0 <= x_disp < disp_w and 0 <= y_disp < disp_h):
            self.pixel_info_var.set(
                "Di chuột lên ảnh để xem tọa độ và giá trị pixel..."
            )
            return

        # Map sang ảnh gốc
        x_img = int(x_disp * self.scale_x)
        y_img = int(y_disp * self.scale_y)

        try:
            pixel = self.image.getpixel((x_img, y_img))
        except Exception:
            self.pixel_info_var.set("Ngoài vùng ảnh.")
            return

        mode = self.image.mode
        if mode == "L":
            self.pixel_info_var.set(
                f"Toạ độ (x, y) = ({x_img}, {y_img}) | Gray = {pixel}"
            )
        elif mode == "RGB":
            r, g, b = pixel
            self.pixel_info_var.set(
                f"Toạ độ (x, y) = ({x_img}, {y_img}) | R={r}, G={g}, B={b}"
            )
        else:
            self.pixel_info_var.set(
                f"Toạ độ (x, y) = ({x_img}, {y_img}) | Pixel: {pixel} (mode={mode})"
            )
