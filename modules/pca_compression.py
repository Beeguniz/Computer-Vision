# modules/pca_compression.py
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk


class PCACompressionFrame(ttk.Frame):
    """
    Màn hình mô-đun: PCA & Face Recognition (Eigenfaces)

    - Chọn thư mục tập huấn luyện khuôn mặt:
        + Mỗi thư mục con = 1 người (label)
        + Ảnh trong thư mục con = các mẫu khuôn mặt
    - Chuẩn hoá kích thước ảnh, biến thành vector.
    - Huấn luyện PCA (Eigenfaces) bằng SVD.
    - Mở ảnh kiểm tra, chiếu vào không gian PCA, tìm mẫu gần nhất.
    """

    def __init__(self, parent, on_back=None):
        super().__init__(parent, padding=8)
        self.on_back = on_back

        # ===== Cấu hình ảnh khuôn mặt =====
        self.face_size = (80, 80)  # (width, height) cố định cho toàn bộ dữ liệu

        # Dữ liệu tập huấn luyện
        self.face_train_data = None     # shape (n_samples, n_pixels), float32/float64
        self.face_labels = []           # list[str], label mỗi mẫu (theo tên folder)
        self.face_mean = None           # shape (n_pixels,)
        self.face_eigvecs = None        # shape (k, n_pixels)
        self.face_train_proj = None     # shape (n_samples, k)

        # Số thành phần PCA dùng cho Eigenfaces
        self.n_components_face = tk.IntVar(value=20)

        # Thông tin UI
        self.face_dataset_dir = None
        self.face_status_var = tk.StringVar(value="Chưa tải dữ liệu khuôn mặt.")
        self.face_result_var = tk.StringVar(value="Chưa nhận dạng.")

        # Ảnh test để hiển thị
        self.face_test_img = None       # PIL Image
        self.tk_face_test = None        # PhotoImage

        self.face_canvas_w = 160
        self.face_canvas_h = 160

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
            text="PCA & Ứng dụng Nhận dạng Khuôn mặt (Eigenfaces)",
            style="Header.TLabel",
            justify="left"
        )
        title_label.pack(side="left", padx=(10, 0))

        # ---------- MAIN LAYOUT ----------
        main_frame = ttk.Frame(self)
        main_frame.pack(fill="both", expand=True)

        left_frame = ttk.Labelframe(
            main_frame,
            text="Thiết lập PCA & Tập dữ liệu khuôn mặt",
            style="Section.TLabelframe",
        )
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=5)

        right_frame = ttk.Labelframe(
            main_frame,
            text="Minh họa Nhận dạng Khuôn mặt",
            style="Section.TLabelframe",
        )
        right_frame.grid(row=0, column=1, sticky="nsew", pady=5)

        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=2)
        main_frame.grid_rowconfigure(0, weight=1)

        # ===== LEFT: CONTROL =====
        btn_face_dir = ttk.Button(
            left_frame,
            text="Chọn thư mục tập huấn luyện khuôn mặt...",
            command=self.select_face_dataset_dir,
        )
        btn_face_dir.pack(fill="x", padx=8, pady=(8, 4))

        ttk.Label(
            left_frame,
            text="Cấu trúc thư mục gợi ý:\n"
                 " dataset/\n"
                 "   ├─ Alice/  (nhiều ảnh Alice)\n"
                 "   └─ Bob/    (nhiều ảnh Bob)",
            style="Info.TLabel",
            justify="left",
            wraplength=260,
        ).pack(fill="x", padx=8, pady=(0, 6))

        ttk.Label(
            left_frame,
            text="Số thành phần PCA (Eigenfaces):",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(4, 2))

        face_k_frame = ttk.Frame(left_frame)
        face_k_frame.pack(fill="x", padx=8, pady=(0, 2))

        self.face_k_label = ttk.Label(
            face_k_frame,
            text=str(self.n_components_face.get()),
            style="Info.TLabel",
        )
        self.face_k_label.pack(side="right")

        face_k_scale = ttk.Scale(
            left_frame,
            from_=2,
            to=80,
            orient="horizontal",
            command=lambda v: self._on_face_k_changed(v),
        )
        face_k_scale.set(self.n_components_face.get())
        face_k_scale.pack(fill="x", padx=8, pady=(0, 4))

        btn_face_train = ttk.Button(
            left_frame,
            text="Huấn luyện PCA (Eigenfaces)",
            command=self.train_face_pca,
        )
        btn_face_train.pack(fill="x", padx=8, pady=(6, 2))

        btn_face_test = ttk.Button(
            left_frame,
            text="Mở ảnh kiểm tra & nhận dạng...",
            command=self.recognize_face,
        )
        btn_face_test.pack(fill="x", padx=8, pady=(0, 6))

        ttk.Label(
            left_frame,
            text="Trạng thái tập dữ liệu:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(4, 0))

        ttk.Label(
            left_frame,
            textvariable=self.face_status_var,
            style="Info.TLabel",
            wraplength=260,
            justify="left",
        ).pack(fill="x", padx=8, pady=(0, 4))

        ttk.Label(
            left_frame,
            text="Kết quả nhận dạng:",
            style="Info.TLabel",
        ).pack(anchor="w", padx=8, pady=(4, 0))

        ttk.Label(
            left_frame,
            textvariable=self.face_result_var,
            style="Info.TLabel",
            wraplength=260,
            justify="left",
        ).pack(fill="x", padx=8, pady=(0, 8))

        # ===== RIGHT: DISPLAY TEST FACE =====
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)

        face_show_frame = ttk.Frame(right_frame)
        face_show_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        ttk.Label(face_show_frame, text="Ảnh kiểm tra", style="Info.TLabel").pack(
            anchor="w", padx=2, pady=(0, 2)
        )

        self.canvas_face_test = tk.Canvas(
            face_show_frame,
            width=self.face_canvas_w,
            height=self.face_canvas_h,
            bg="#222222",
            highlightthickness=1,
            highlightbackground="#aaaaaa",
        )
        self.canvas_face_test.pack(
            fill="none",
            expand=False,
            padx=2,
            pady=(0, 2)
        )

        self.canvas_face_test.bind(
            "<Configure>", lambda e: self._redraw_face_canvas()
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
    def _on_face_k_changed(self, value):
        try:
            v = int(float(value))
        except ValueError:
            v = self.n_components_face.get()
        self.n_components_face.set(v)
        self.face_k_label.config(text=str(v))

    # =====================================================
    # LOAD DATASET
    # =====================================================
    def select_face_dataset_dir(self):
        directory = filedialog.askdirectory(
            title="Chọn thư mục chứa dữ liệu khuôn mặt\n(Mỗi subfolder là 1 người)"
        )
        if not directory:
            return

        self.face_dataset_dir = directory
        self.face_train_data = None
        self.face_labels = []
        self.face_mean = None
        self.face_eigvecs = None
        self.face_train_proj = None

        try:
            X, labels = self._load_face_dataset(directory)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi đọc dữ liệu khuôn mặt:\n{e}")
            self.face_status_var.set("Lỗi khi đọc dữ liệu khuôn mặt.")
            return

        if X.size == 0 or len(labels) == 0:
            self.face_status_var.set("Không tìm thấy ảnh hợp lệ trong thư mục.")
            return

        self.face_train_data = X
        self.face_labels = labels

        w, h = self.face_size
        self.face_status_var.set(
            f"Đã tải dữ liệu từ: {os.path.basename(directory)}\n"
            f"Số mẫu: {self.face_train_data.shape[0]}, "
            f"kích thước ảnh: {w}x{h}."
        )

    def _load_face_dataset(self, directory: str):
        """
        Đọc ảnh khuôn mặt từ thư mục:
        - Mỗi thư mục con = 1 nhãn (label)
        - Các file ảnh trong đó = mẫu của người đó
        Tất cả resize về self.face_size và convert("L").
        """
        images = []
        labels = []
        w, h = self.face_size

        for sub in sorted(os.listdir(directory)):
            sub_path = os.path.join(directory, sub)
            if not os.path.isdir(sub_path):
                continue

            label = sub  # tên folder = label

            for fname in sorted(os.listdir(sub_path)):
                fpath = os.path.join(sub_path, fname)
                if not os.path.isfile(fpath):
                    continue

                ext = os.path.splitext(fname)[1].lower()
                if ext not in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".JPEG", ".pgm"]:
                    continue

                try:
                    img = Image.open(fpath).convert("L")
                except Exception:
                    continue

                img = img.resize((w, h), Image.BILINEAR)
                arr = np.array(img, dtype=np.float32).flatten()
                images.append(arr)
                labels.append(label)

        if not images:
            return np.array([]), []

        X = np.stack(images, axis=0)   # (n_samples, n_pixels)
        return X, labels

    # =====================================================
    # TRAIN PCA (EIGENFACES)
    # =====================================================
    def train_face_pca(self):
        if self.face_train_data is None or len(self.face_labels) == 0:
            messagebox.showinfo(
                "Thông báo",
                "Vui lòng chọn thư mục tập huấn luyện khuôn mặt trước.",
            )
            return

        X = self.face_train_data  # shape (n_samples, n_pixels)
        n_samples, n_pixels = X.shape
        k = self.n_components_face.get()

        max_k = min(n_samples, n_pixels)
        if k > max_k:
            k = max_k
            self.n_components_face.set(k)
            self.face_k_label.config(text=str(k))

        try:
            # Chuẩn hóa: trừ mean
            mean_face = np.mean(X, axis=0)
            X_centered = X - mean_face

            # SVD: X_centered = U S V^T
            U, S, VT = np.linalg.svd(X_centered, full_matrices=False)
            eigvecs = VT[:k, :]       # (k, n_pixels)

            # Chiếu training samples vào không gian đặc trưng
            train_proj = X_centered @ eigvecs.T   # (n_samples, k)

            self.face_mean = mean_face
            self.face_eigvecs = eigvecs
            self.face_train_proj = train_proj

        except Exception as e:
            messagebox.showerror(
                "Lỗi", f"Lỗi khi huấn luyện PCA (Eigenfaces):\n{e}"
            )
            return

        self.face_status_var.set(
            f"Tập dữ liệu: {n_samples} mẫu.\n"
            f"Đã huấn luyện PCA với k = {k} eigenfaces."
        )

    # =====================================================
    # RECOGNITION
    # =====================================================
    def recognize_face(self):
        if (
            self.face_train_data is None
            or self.face_eigvecs is None
            or self.face_mean is None
            or self.face_train_proj is None
        ):
            messagebox.showinfo(
                "Thông báo",
                "Vui lòng chọn dữ liệu và huấn luyện PCA (Eigenfaces) trước.",
            )
            return

        filetypes = [
            ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.pgm"),
            ("All files", "*.*"),
        ]
        filepath = filedialog.askopenfilename(
            title="Chọn ảnh khuôn mặt cần nhận dạng", filetypes=filetypes
        )
        if not filepath:
            return

        try:
            img = Image.open(filepath).convert("L")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở ảnh kiểm tra:\n{e}")
            return

        # Resize về kích thước chuẩn của tập huấn luyện
        w, h = self.face_size
        img = img.resize((w, h), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32).flatten()

        # Lưu để hiển thị
        self.face_test_img = img
        self._set_face_test_image(img)

        # Chuẩn hóa và chiếu vào không gian PCA
        try:
            x_centered = arr - self.face_mean
            feat = x_centered @ self.face_eigvecs.T  # (k,)
            # Tính khoảng cách đến các mẫu training trong không gian đặc trưng
            dists = np.linalg.norm(self.face_train_proj - feat, axis=1)
            idx_min = np.argmin(dists)
            best_label = self.face_labels[idx_min]
            best_dist = dists[idx_min]
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi nhận dạng khuôn mặt:\n{e}")
            return

        self.face_result_var.set(
            f"Dự đoán: {best_label}\n"
            f"Khoảng cách trong không gian PCA: {best_dist:.2f}"
        )

    def _set_face_test_image(self, img: Image.Image):
        """
        Lưu ảnh kiểm tra (PIL) và vẽ lên canvas.
        """
        self._draw_image_on_canvas(
            img,
            self.canvas_face_test,
            which="face_test"
        )

    def _redraw_face_canvas(self):
        if self.face_test_img is not None:
            self._draw_image_on_canvas(
                self.face_test_img,
                self.canvas_face_test,
                which="face_test"
            )

    # =====================================================
    # DRAWING HELPER
    # =====================================================
    def _draw_image_on_canvas(self, img: Image.Image, canvas: tk.Canvas, which: str):
        """
        Scale ảnh để fit canvas, vẽ từ (0,0).
        """
        if img is None:
            return

        canvas.update_idletasks()
        c_w = canvas.winfo_width() or self.face_canvas_w
        c_h = canvas.winfo_height() or self.face_canvas_h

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

        if which == "face_test":
            self.tk_face_test = tk_img
