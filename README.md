# Helmet Detection System - YOLOv11

Hệ thống phát hiện mũ bảo hiểm thời gian thực sử dụng YOLOv11.

## Tính năng

- ✅ Phát hiện mũ bảo hiểm thời gian thực từ camera
- ✅ Trạng thái: **OK** (có mũ) / **WARNING** (không có mũ)
- ✅ Thông báo tiếng Anh: "Helmet detected - OK" / "WARNING: Please wear a safety helmet!"
- ✅ Hỗ trợ train model tùy chỉnh
- ✅ Tự động tải model YOLOv11 pretrained

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy chương trình

```bash
python helmet_detector.py
```

### Chế độ 1: Phát hiện thời gian thực (Camera)
- Mở camera và phát hiện mũ bảo hiểm real-time
- Nhấn `q` để thoát, `s` để chụp ảnh

### Chế độ 2: Train model mới
- Cần dataset định dạng YOLO (có file `data.yaml`)
- Tải dataset từ: https://universe.roboflow.com/ (tìm "helmet detection") hoặc Kaggle

### Chế độ 3: Test trên ảnh/video
- Test model trên file ảnh hoặc video có sẵn

## Cấu trúc Dataset (YOLO format)

```
helmet_dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

File `data.yaml` mẫu:
```yaml
path: ./helmet_dataset
train: train/images
val: val/images
test: test/images

nc: 3
names: ['helmet', 'no_helmet', 'person']
```

## Tải Dataset có sẵn

1. **Roboflow Universe**: https://universe.roboflow.com/ → Tìm "helmet detection" hoặc "hard hat detection"
2. **Kaggle**: https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection
3. **GitHub**: Tìm "helmet detection dataset yolov8/yolov11"

Sau khi tải, giải nén và đặt vào thư mục `helmet_dataset/`.

## Model

- Model mặc định: `yolo11n.pt` (YOLOv11 nano - nhẹ, nhanh)
- Sau khi train: `runs/detect/train/weights/best.pt`
- Sử dụng model đã train: `HelmetDetector(model_path='path/to/best.pt')`

## Yêu cầu hệ thống

- Python 3.8+
- Camera webcam
- GPU (khuyên dùng cho training, không bắt buộc cho inference)

## License

MIT License