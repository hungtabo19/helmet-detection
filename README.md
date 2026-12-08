# Helmet Detection System - YOLOv11

Hệ thống phát hiện mũ bảo hiểm thời gian thực sử dụng YOLOv11. **Hoàn toàn tự động** - không cần tải dataset thủ công.

## 🚀 Chạy ngay (Một lệnh duy nhất)

```bash
git clone https://github.com/hungtabo19/helmet-detection.git
cd helmet-detection
pip install -r requirements.txt
python run_all.py
```

**`run_all.py` tự động thực hiện:**
1. ✅ Tạo dataset tổng hợp (2000 ảnh train/val) - **không cần tải từ ngoài**
2. ✅ Train YOLOv11n (50 epochs, early stopping)
3. ✅ Chạy detection realtime với model vừa train

---

## 📁 Các file chính

| File | Mô tả |
|------|-------|
| `run_all.py` | **ALL-IN-ONE**: Tạo data → Train → Detect (chạy file này là xong) |
| `generate_synthetic_data.py` | Tạo dataset tổng hợp (person + helmet/no_helmet) |
| `auto_train.py` | Tự động hóa: tải Roboflow → Train → Detect (có CLI) |
| `helmet_detector.py` | Class hoàn chỉnh, 3 chế độ, status OK/WARNING |
| `quick_start.py` | Demo nhanh: detect person chỉ dùng model pretrained |
| `demo.py` | Demo có mô phỏng helmet (random) |

---

## 🎯 Cách chạy khác nhau

### 1. TOÀN TỰ ĐỘNG (Khuyên dùng)
```bash
python run_all.py
```
→ Tự tạo 2000 ảnh train, train 50 epochs, chạy camera realtime.

### 2. TỰ ĐỘNG CÓ TUỲ CHỈNH
```bash
# Chỉ tạo data
python generate_synthetic_data.py --samples 3000 --output my_dataset

# Chỉ train (có data sẵn)
python auto_train.py --train --epochs 100 --model s

# Train với Roboflow dataset
python auto_train.py --all --rf-key YOUR_KEY --rf-workspace WS --rf-project PROJ

# Chỉ detect với model đã train
python auto_train.py --detect --model-path runs/helmet_train/weights/best.pt
```

### 3. DEMO NHANH (Không train)
```bash
python quick_start.py
```
→ Detect person bằng YOLOv11 pretrained, hiển thị vùng đầu.

---

## 🤖 Logic Detection

| Trạng thái | Điều kiện | Màu | Thông báo |
|------------|-----------|-----|-----------|
| **OK** | Có người + Có mũ + Không có no_helmet | 🟢 Xanh | `Helmet detected - OK` |
| **WARNING** | Có người + (Không mũ HOẶC Có no_helmet) | 🔴 Đỏ | `WARNING: Please wear a safety helmet!` |
| **NO PERSON** | Không phát hiện người | 🟠 Cam | `No person detected` |

---

## 📊 Dataset tổng hợp tự tạo

`generate_synthetic_data.py` tạo dataset bằng cách:
1. Tạo background ngẫu nhiên (hoặc chụp từ camera)
2. Vẽ person giả (hình chữ nhật + ellipse đầu)
3. **50% sample**: Dán mũ bảo hiểm lên đầu (random màu: vàng/đỏ/trắng/cam/xanh)
4. **50% sample**: Không dán mũ → label `no_helmet`
5. Xuất format YOLO: ảnh + label `.txt` (class 0=helmet, 1=no_helmet, 2=person)

Cấu trúc output:
```
helmet_dataset/
├── data.yaml
├── train/
│   ├── images/ (1600 ảnh)
│   └── labels/ (1600 file .txt)
└── val/
    ├── images/ (400 ảnh)
    └── labels/ (400 file .txt)
```

---

## ⚙️ Yêu cầu hệ thống

- Python 3.8+
- Webcam
- **GPU** (khuyên dùng cho training, CPU cũng chạy được)
- RAM ≥ 8GB

---

## 📦 Dependencies

```txt
opencv-python>=4.8.0
ultralytics>=8.0.0
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
requests>=2.31.0
PyYAML>=6.0
roboflow>=1.0.0  # tùy chọn, cho auto_train.py
```

Cài đặt: `pip install -r requirements.txt`

---

## 🔗 Repository

**https://github.com/hungtabo19/helmet-detection**

---

## 📝 License

MIT License