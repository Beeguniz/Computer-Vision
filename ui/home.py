# ui/home.py
import tkinter as tk
from tkinter import ttk


class HomeScreen(ttk.Frame):
    """
    Trang chủ – hiển thị danh sách các nhóm chức năng xử lý ảnh.
    """

    def __init__(self, parent, on_select_module):
        super().__init__(parent, padding=20)
        self.parent = parent
        self.on_select_module = on_select_module

        self._configure_style()
        self._build_layout()

    def _configure_style(self):
        style = ttk.Style()
        # Sử dụng theme mặc định; bạn có thể đổi sang 'clam', 'alt', 'default', ...
        style.theme_use("clam")

        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 18, "bold")
        )
        style.configure(
            "Subtitle.TLabel",
            font=("Segoe UI", 11),
            foreground="#555555"
        )
        style.configure(
            "Module.TButton",
            font=("Segoe UI", 11),
            padding=10
        )

    def _build_layout(self):
        # Tiêu đề
        title_label = ttk.Label(
            self,
            text="ỨNG DỤNG XỬ LÝ ẢNH SỐ",
            style="Title.TLabel"
        )
        title_label.grid(row=0, column=0, columnspan=2, sticky="w")

        subtitle_label = ttk.Label(
            self,
            text="Chọn nhóm chức năng xử lý ảnh mà bạn muốn thực hiện:",
            style="Subtitle.TLabel"
        )
        subtitle_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 15))

        # Danh sách module: (text_nút, mô tả, module_key)
        modules = [
            (
                "Cơ sở xử lý ảnh số",
                "Digital Imaging Fundamentals",
                "digital_fundamentals",
            ),
            (
                "Tăng cường ảnh (Xử lý theo điểm)",
                "Image Enhancement (Point Processing)",
                "point_processing",
            ),
            (
                "Xử lý Histogram",
                "Histogram Processing",
                "histogram_processing",
            ),
            (
                "Lọc không gian (Spatial Filtering)",
                "Spatial Filtering",
                "spatial_filtering",
            ),
            (
                "Xử lý miền tần số",
                "Frequency Domain Processing",
                "frequency_domain",
            ),
            (
                "PCA & Nhận dạng khuôn mặt",
                "PCA & Face Recognition (Eigenfaces)",
                "pca_compression",   # module PCA hiện tại
            ),
            (
                "Nén ảnh (Huffman & RLC)",
                "Image Compression (Lossless: Huffman, RLC)",
                "image_compression",  # module nén ảnh riêng
            ),
            (
                "Khôi phục ảnh & Hình thái học",
                "Image Restoration & Morphological Processing",
                "restoration_morphology",
            ),
            (
                "Phân đoạn ảnh",
                "Image Segmentation",
                "segmentation",       # tách riêng segmentation
            ),
            (
                "Chuẩn JPEG",
                "JPEG Compression Standard",
                "jpeg_standard",      # tách riêng chuẩn JPEG
            ),
        ]

        # Khung chứa các nút module
        modules_frame = ttk.Frame(self)
        modules_frame.grid(row=2, column=0, columnspan=2, sticky="nsew")

        # Cho phép giãn
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        modules_frame.grid_columnconfigure(0, weight=1)
        modules_frame.grid_columnconfigure(1, weight=1)

        # Tạo nút theo dạng lưới 2 cột
        for idx, (vn_text, en_text, key) in enumerate(modules):
            row = idx // 2
            col = idx % 2

            frame = ttk.Frame(modules_frame, padding=10)
            frame.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
            modules_frame.grid_rowconfigure(row, weight=1)

            btn = ttk.Button(
                frame,
                text=vn_text,
                style="Module.TButton",
                command=lambda k=key: self._on_click_module(k)
            )
            btn.pack(fill="x")

            # Dòng mô tả tiếng Anh nhỏ phía dưới để gợi nhớ nội dung học phần
            desc_label = ttk.Label(
                frame,
                text=en_text,
                font=("Segoe UI", 9),
                foreground="#666666"
            )
            desc_label.pack(anchor="w", pady=(5, 0))

        # Thanh trạng thái đơn giản
        self.status_var = tk.StringVar()
        self.status_var.set("Sẵn sàng. Vui lòng chọn một nhóm chức năng xử lý ảnh.")
        status_label = ttk.Label(
            self,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            foreground="#444444"
        )
        status_label.grid(row=3, column=0, columnspan=2, sticky="we", pady=(20, 0))

    def _on_click_module(self, module_key: str):
        # Cập nhật trạng thái
        names = {
            "digital_fundamentals": "Cơ sở xử lý ảnh số",
            "point_processing": "Tăng cường ảnh (Xử lý theo điểm)",
            "histogram_processing": "Xử lý Histogram",
            "spatial_filtering": "Lọc không gian (Spatial Filtering)",
            "frequency_domain": "Xử lý miền tần số",
            "pca_compression": "PCA & Nhận dạng khuôn mặt",
            "image_compression": "Nén ảnh (Huffman & RLC)",
            "restoration_morphology": "Khôi phục ảnh & Hình thái học",
            "segmentation": "Phân đoạn ảnh",
            "jpeg_standard": "Chuẩn JPEG",
        }
        vn_name = names.get(module_key, module_key)
        self.status_var.set(f"Đang chọn: {vn_name} (module: {module_key})")

        # Gọi callback về main app – sau này dùng để mở cửa sổ/module tương ứng
        if callable(self.on_select_module):
            self.on_select_module(module_key)
