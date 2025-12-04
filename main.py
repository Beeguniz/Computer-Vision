# main.py
import tkinter as tk
from tkinter import ttk

from modules.spatial_filtering import SpatialFilteringFrame
from ui.home import HomeScreen
from modules.digital_fundamentals import DigitalFundamentalsFrame
from modules.point_processing import PointProcessingFrame
from modules.histogram_processing import HistogramProcessingFrame
from modules.frequency_domain import FrequencyDomainFrame
from modules.pca_compression import PCACompressionFrame
from modules.image_compression import ImageCompressionFrame
from modules.restoration_morphology import RestorationMorphologyFrame
from modules.segmentation import SegmentationFrame
from modules.jpeg_standard import JPEGStandardFrame


class ImageProcessingApp(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Ứng dụng xử lý ảnh số")
        self.configure(bg="#f5f5f5")

        # Kích thước và căn giữa cửa sổ chính
        window_width = 900
        window_height = 550
        self._center_window(window_width, window_height)

        # Khung container để chứa "màn hình hiện tại"
        self.container = ttk.Frame(self)
        self.container.pack(fill="both", expand=True)

        self.current_screen = None

        # Hiển thị Trang chủ lúc khởi động
        self.show_home()

    def _center_window(self, width, height):
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        x = int((screen_width - width) / 2)
        y = int((screen_height - height) / 2)
        self.geometry(f"{width}x{height}+{x}+{y}")

    # ---------------------------------------------------------
    # HÀM TIỆN ÍCH: XÓA MÀN HÌNH HIỆN TẠI
    # ---------------------------------------------------------
    def _clear_screen(self):
        if self.current_screen is not None:
            self.current_screen.destroy()
            self.current_screen = None

    # ---------------------------------------------------------
    # MÀN HÌNH TRANG CHỦ
    # ---------------------------------------------------------
    def show_home(self):
        """Hiển thị màn hình Trang chủ."""
        self._clear_screen()
        self.current_screen = HomeScreen(
            self.container,
            on_select_module=self.open_module
        )
        self.current_screen.pack(fill="both", expand=True)

    # ---------------------------------------------------------
    # MỞ CÁC MODULE
    # ---------------------------------------------------------
    def open_module(self, module_key: str):
        """
        Được gọi khi người dùng chọn module ở Trang chủ.
        Nhiệm vụ: xóa Trang chủ và hiển thị màn hình module tương ứng.
        """
        from tkinter import messagebox

        self._clear_screen()

        if module_key == "digital_fundamentals":
            self.current_screen = DigitalFundamentalsFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        elif module_key == "point_processing":
            self.current_screen = PointProcessingFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        elif module_key == "histogram_processing":
            self.current_screen = HistogramProcessingFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        elif module_key == "spatial_filtering":
            self.current_screen = SpatialFilteringFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        elif module_key == "frequency_domain":
            self.current_screen = FrequencyDomainFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        elif module_key == "pca_compression":
            # Giờ module này chỉ làm PCA + nhận dạng khuôn mặt (Eigenfaces)
            self.current_screen = PCACompressionFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        elif module_key == "image_compression":
            # Nén ảnh Huffman & RLC
            self.current_screen = ImageCompressionFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        elif module_key == "segmentation":
            self.current_screen = SegmentationFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        elif module_key == "jpeg_standard":
            self.current_screen = JPEGStandardFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)
        elif module_key == "restoration_morphology":
            self.current_screen = RestorationMorphologyFrame(
                self.container,
                on_back=self.show_home
            )
            self.current_screen.pack(fill="both", expand=True)

        else:
            messagebox.showinfo(
                "Thông báo",
                f"Module '{module_key}' hiện chưa được triển khai."
            )
            self.show_home()


if __name__ == "__main__":
    app = ImageProcessingApp()
    app.mainloop()
