# Image Processing App (Tkinter)

Ứng dụng xử lý ảnh số phục vụ học phần “Digital Image Processing”.  
Viết bằng **Python + Tkinter**, tập trung minh hoạ các khái niệm cơ bản: histogram, lọc không gian, miền tần số, PCA, nén ảnh (Huffman/RLC, JPEG), khôi phục ảnh, hình thái học, phân đoạn ảnh.

---

## 1. Chức năng chính (Modules)

Màn hình chính (`HomeScreen`) hiển thị các nhóm chức năng, tương ứng với các module:

1. **Cơ sở xử lý ảnh số** (`digital_fundamentals`)
   - Xem ảnh, hiển thị thông tin pixel, tọa độ, giá trị mức xám.
   - Phục vụ minh hoạ khái niệm ảnh số, tọa độ, pixel value.

2. **Tăng cường ảnh (Xử lý theo điểm)** (`point_processing`)
   - Các phép biến đổi mức xám theo điểm: negative, log, gamma, contrast stretching…
   - Minh hoạ lý thuyết point processing.

3. **Xử lý Histogram** (`histogram_processing`)
   - Histogram Equalization (Cân bằng histogram).
   - Histogram Matching (Biến đổi histogram theo ảnh mẫu).
   - So sánh histogram ảnh gốc / ảnh sau xử lý.

4. **Lọc không gian (Spatial Filtering)** (`spatial_filtering`)
   - Correlation / Convolution.
   - Smoothing (mean/box filter), median filter.
   - Sharpening filters.

5. **Xử lý miền tần số** (`frequency_domain`)
   - Biến đổi Fourier (magnitude/phase).
   - Lọc thông thấp / thông cao trong miền tần số (demo).

6. **PCA & Nhận dạng khuôn mặt (Eigenfaces)** (`pca_compression`)
   - Chuẩn hoá dữ liệu ảnh khuôn mặt (grayscale, resize).
   - Huấn luyện PCA (Eigenfaces) từ thư mục dataset (mỗi folder = 1 người).
   - Nhận dạng khuôn mặt bằng so sánh khoảng cách trong không gian PCA.

7. **Nén ảnh (Huffman & RLC)** (`image_compression`)
   - Nén không mất mát (lossless) với Run-Length Coding, Huffman Coding (demo).
   - Phục vụ minh hoạ khái niệm redundancy, coding.

8. **Khôi phục ảnh & Hình thái học** (`restoration_morphology`)
   - Thêm nhiễu:
     - Gaussian noise.
     - Salt & Pepper noise.
   - Khôi phục (Image Restoration):
     - Mean filter.
     - Median filter.
   - Morphological Processing trên ảnh nhị phân:
     - Dilation, Erosion, Opening, Closing, Boundary extraction.

9. **Phân đoạn ảnh (Segmentation)** (`segmentation`)
   - Global threshold (ngưỡng cố định).
   - Otsu’s thresholding (tự động tìm ngưỡng).
   - Adaptive mean thresholding (ngưỡng cục bộ).
   - Edge-based segmentation với Sobel + threshold.

10. **Chuẩn JPEG** (`jpeg_standard`)
    - Demo pipeline JPEG (luminance channel):
      - Chuyển grayscale, chia khối 8×8.
      - DCT 2D, shift -128.
      - Lượng tử hoá với ma trận Q50 và hệ số quality (1–100).
      - Giải lượng tử + IDCT → ảnh tái tạo (lossy).
    - Hiển thị số hệ số DCT khác 0 trước/sau lượng tử (sparsity).

---

## 2. Yêu cầu hệ thống

- **Python**: khuyến nghị Python 3.10+ (hiện bạn đang dùng 3.13).
- **Thư viện Python** (cài bằng `pip`):
  - `numpy`
  - `Pillow`
  - `pyinstaller` (chỉ cần nếu muốn đóng gói `.exe`)

Tkinter tích hợp sẵn trong bản Python cho Windows, không cần cài thêm.

---

## 3. Cài đặt môi trường

### 3.1. Clone / copy project

Giả sử project đặt tại:

```text
D:\image_processing_app\
    main.py
    ui\
    modules\
    ...
