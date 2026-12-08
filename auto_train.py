#!/usr/bin/env python3
"""
Tự động hóa hoàn toàn: Tải dataset -> Train YOLOv11 -> Chạy detection
Không cần can thiệp thủ công
"""

import os
import sys
import zipfile
import urllib.request
import shutil
from pathlib import Path
from ultralytics import YOLO
import cv2


class AutoHelmetTrainer:
    def __init__(self):
        self.project_dir = Path(__file__).parent
        self.dataset_dir = self.project_dir / "helmet_dataset"
        self.data_yaml = self.dataset_dir / "data.yaml"
        
    def download_dataset(self, roboflow_api_key=None, roboflow_workspace=None, roboflow_project=None, roboflow_version=None):
        """Tải dataset helmet detection từ Roboflow"""
        print("=" * 60)
        print("ĐANG TẢI DATASET HELMET DETECTION")
        print("=" * 60)
        
        if self.data_yaml.exists() and any((self.dataset_dir / 'train' / 'images').glob('*')):
            print("✅ Dataset đã tồn tại và có dữ liệu, bỏ qua tải xuống")
            return True
            
        # Tạo thư mục
        self.dataset_dir.mkdir(exist_ok=True)
        
        # Nếu có API key Roboflow, tải tự động
        if roboflow_api_key and roboflow_workspace and roboflow_project:
            try:
                from roboflow import Roboflow
                print(f"📥 Đang tải từ Roboflow: {roboflow_workspace}/{roboflow_project} v{roboflow_version}")
                rf = Roboflow(api_key=roboflow_api_key)
                project = rf.workspace(roboflow_workspace).project(roboflow_project)
                version = project.version(roboflow_version)
                dataset = version.download("yolov8", location=str(self.dataset_dir))
                print(f"✅ Đã tải dataset: {dataset.location}")
                
                # Cập nhật data.yaml path
                self._fix_data_yaml_path(dataset.location)
                return True
            except Exception as e:
                print(f"⚠️  Lỗi tải Roboflow: {e}")
                print("   Chuyển sang tạo cấu trúc mẫu...")
        
        # Thử tải dataset mẫu từ GitHub (public hardhat dataset)
        return self._download_sample_dataset()
    
    def _download_sample_dataset(self):
        """Tải dataset mẫu công khai từ GitHub"""
        print("📥 Đang thử tải dataset mẫu từ GitHub...")
        
        sample_urls = [
            "https://github.com/ultralytics/yolov5/releases/download/v1.0/hardhat.zip",
        ]
        
        for url in sample_urls:
            try:
                zip_path = self.dataset_dir / "temp_dataset.zip"
                print(f"   Tải từ: {url}")
                urllib.request.urlretrieve(url, zip_path)
                
                # Giải nén
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(self.dataset_dir)
                
                zip_path.unlink()
                
                # Tìm data.yaml hoặc tạo mới
                self._organize_downloaded_dataset()
                print("✅ Đã tải và giải nén dataset mẫu")
                return True
                
            except Exception as e:
                print(f"   ❌ Lỗi: {e}")
                continue
        
        print("⚠️  Không tải được dataset mẫu, tạo cấu trúc trống...")
        return self.create_sample_dataset()
    
    def _organize_downloaded_dataset(self):
        """Tổ chức lại dataset sau khi tải"""
        # Tìm các file ảnh/label
        for split in ['train', 'val', 'test']:
            img_dir = self.dataset_dir / split / 'images'
            lbl_dir = self.dataset_dir / split / 'labels'
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
        
        # Di chuyển file nếu cần
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            for img_file in self.dataset_dir.rglob(ext):
                if 'train' in str(img_file) or 'val' in str(img_file) or 'test' in str(img_file):
                    continue
                # Di chuyển về train/images mặc định
                dst = self.dataset_dir / 'train' / 'images' / img_file.name
                shutil.move(str(img_file), str(dst))
        
        # Tạo data.yaml
        self._create_data_yaml()
    
    def _fix_data_yaml_path(self, dataset_location):
        """Sửa path trong data.yaml sau khi tải từ Roboflow"""
        data_yaml_path = Path(dataset_location) / "data.yaml"
        if data_yaml_path.exists():
            # Copy về thư mục project
            shutil.copy(data_yaml_path, self.data_yaml)
            # Sửa path tuyệt đối
            content = self.data_yaml.read_text()
            content = content.replace('path: .', f'path: {self.dataset_dir.absolute()}')
            self.data_yaml.write_text(content)
            print(f"✅ Đã cập nhật data.yaml: {self.data_yaml}")
    
    def create_sample_dataset(self):
        """Tạo cấu trúc dataset mẫu và data.yaml"""
        print("\n📁 Tạo cấu trúc dataset...")
        
        # Tạo thư mục con
        for split in ['train', 'val', 'test']:
            (self.dataset_dir / split / 'images').mkdir(parents=True, exist_ok=True)
            (self.dataset_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Tạo data.yaml
        data_yaml_content = f"""path: {self.dataset_dir.absolute()}
train: train/images
val: val/images
test: test/images

nc: 3
names: ['helmet', 'no_helmet', 'person']
"""
        self.data_yaml.write_text(data_yaml_content)
        print(f"✅ Đã tạo: {self.data_yaml}")
        
        # Tạo file README hướng dẫn
        readme = self.dataset_dir / "README_DATASET.txt"
        readme.write_text("""DATASET HELMET DETECTION

Để train model chính xác, bạn cần đặt ảnh và label vào:
- train/images/  + train/labels/
- val/images/    + val/labels/
- test/images/   + test/labels/

TẢI DATASET TỰ ĐỘNG (chạy lệnh sau trong terminal):

Option 1 - Roboflow CLI (khuyên dùng):
```bash
pip install roboflow
roboflow download --workspace <workspace> --project <project> --version <version> --format yolov8
```

Option 2 - Kaggle (cần token):
```bash
pip install kaggle
kaggle datasets download -d andrewmvd/hard-hat-detection
unzip hard-hat-detection.zip -d helmet_dataset/
```

Option 3 - Script tự động (nếu có API key):
Chỉnh sửa auto_train.py -> download_dataset() -> thêm API key Roboflow

SAU KHI CÓ DATASET:
Chạy: python auto_train.py --train
""")
        print(f"📖 Hướng dẫn dataset: {readme}")
        
        # Kiểm tra xem có data thực không
        train_imgs = list((self.dataset_dir / 'train' / 'images').glob('*'))
        if not train_imgs:
            print("\n⚠️  CHƯA CÓ DỮ LIỆU TRAIN!")
            print("   Vui lòng tải dataset và đặt vào helmet_dataset/train/images/")
            print("   Xem hướng dẫn tại:", readme)
            return False
            
        return True
    
    def train_model(self, epochs=50, imgsz=640, batch=16, model_size='n'):
        """Train YOLOv11 model"""
        print("\n" + "=" * 60)
        print(f"BẮT ĐẦU TRAIN YOLOv11{model_size.upper()}")
        print("=" * 60)
        
        if not self.data_yaml.exists():
            print("❌ Chưa có data.yaml! Chạy download_dataset() trước.")
            return None
            
        # Kiểm tra data
        train_imgs = list((self.dataset_dir / 'train' / 'images').glob('*'))
        val_imgs = list((self.dataset_dir / 'val' / 'images').glob('*'))
        
        if not train_imgs:
            print("❌ Không có ảnh train! Đặt ảnh vào helmet_dataset/train/images/")
            return None
            
        print(f"📊 Train images: {len(train_imgs)}")
        print(f"📊 Val images: {len(val_imgs)}")
        print(f"⚙️  Epochs: {epochs}, Img size: {imgsz}, Batch: {batch}")
        print(f"🤖 Model: YOLOv11{model_size}.pt")
        
        # Load model
        model_name = f'yolo11{model_size}.pt'
        model = YOLO(model_name)
        
        # Train
        results = model.train(
            data=str(self.data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device='auto',
            project=str(self.project_dir / 'runs'),
            name='helmet_train',
            exist_ok=True,
            patience=20,  # Early stopping
            save=True,
            plots=True,
            verbose=True
        )
        
        best_model = self.project_dir / 'runs' / 'helmet_train' / 'weights' / 'best.pt'
        print(f"\n✅ TRAIN HOÀN TẤT!")
        print(f"🏆 Model tốt nhất: {best_model}")
        
        return str(best_model)
    
    def run_detection(self, model_path=None, camera_index=0):
        """Chạy detection real-time"""
        print("\n" + "=" * 60)
        print("CHẠY PHÁT HIỆN THỜI GIAN THỰC")
        print("=" * 60)
        
        if model_path is None:
            # Tìm model tốt nhất
            best_model = self.project_dir / 'runs' / 'helmet_train' / 'weights' / 'best.pt'
            if best_model.exists():
                model_path = str(best_model)
                print(f"📦 Sử dụng model đã train: {model_path}")
            else:
                model_path = 'yolo11n.pt'
                print(f"⚠️  Chưa có model train, dùng pretrained: {model_path}")
        
        detector = YOLO(model_path)
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"❌ Không mở được camera {camera_index}")
            return
            
        print("\n🎥 Camera đã sẵn sàng. Nhấn 'q' để thoát, 's' để lưu ảnh")
        
        # Class mapping
        helmet_classes = ['helmet', 'hardhat', 'hard_hat', 'safety_helmet']
        no_helmet_classes = ['no_helmet', 'no_hardhat', 'no-hardhat', 'head', 'bare_head']
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Inference
            results = detector(frame, verbose=False, conf=0.4)[0]
            
            annotated = frame.copy()
            detections = []
            
            for box in results.boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = detector.names[cls_id].lower()
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Phân loại
                is_helmet = any(h in cls_name for h in helmet_classes)
                is_no_helmet = any(nh in cls_name for nh in no_helmet_classes)
                is_person = 'person' in cls_name
                
                if is_helmet:
                    label = 'helmet'
                    color = (0, 255, 0)
                elif is_no_helmet:
                    label = 'no_helmet'
                    color = (0, 0, 255)
                elif is_person:
                    label = 'person'
                    color = (255, 0, 0)
                else:
                    label = cls_name
                    color = (255, 255, 0)
                
                detections.append({'label': label, 'conf': conf, 'bbox': (x1, y1, x2, y2), 'color': color})
                
                # Vẽ box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Xác định trạng thái tổng thể
            has_person = any(d['label'] == 'person' for d in detections)
            has_helmet = any(d['label'] == 'helmet' for d in detections)
            has_no_helmet = any(d['label'] == 'no_helmet' for d in detections)
            
            if not has_person:
                status = "NO PERSON"
                msg = "No person detected"
                status_color = (0, 165, 255)  # Orange
            elif has_helmet and not has_no_helmet:
                status = "OK"
                msg = "Helmet detected - OK"
                status_color = (0, 255, 0)  # Green
            else:
                status = "WARNING"
                msg = "WARNING: Please wear a safety helmet!"
                status_color = (0, 0, 255)  # Red
            
            # Status bar
            h, w = annotated.shape[:2]
            cv2.rectangle(annotated, (0, 0), (w, 70), status_color, -1)
            cv2.putText(annotated, f"Status: {status}", (15, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
            cv2.putText(annotated, msg, (15, 62),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Auto Helmet Detection - YOLOv11', annotated)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite('detection_snapshot.jpg', annotated)
                print("💾 Đã lưu: detection_snapshot.jpg")
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Auto Helmet Detection - YOLOv11')
    parser.add_argument('--download', action='store_true', help='Tải dataset')
    parser.add_argument('--train', action='store_true', help='Train model')
    parser.add_argument('--detect', action='store_true', help='Chạy detection')
    parser.add_argument('--all', action='store_true', help='Chạy toàn bộ quy trình')
    parser.add_argument('--epochs', type=int, default=50, help='Số epochs')
    parser.add_argument('--model', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'], help='Model size')
    parser.add_argument('--camera', type=int, default=0, help='Camera index')
    parser.add_argument('--model-path', type=str, help='Đường dẫn model tùy chỉnh')
    
    # Roboflow credentials
    parser.add_argument('--rf-key', type=str, help='Roboflow API key')
    parser.add_argument('--rf-workspace', type=str, help='Roboflow workspace')
    parser.add_argument('--rf-project', type=str, help='Roboflow project name')
    parser.add_argument('--rf-version', type=int, default=1, help='Roboflow version')
    
    args = parser.parse_args()
    
    trainer = AutoHelmetTrainer()
    
    if args.all or (not args.download and not args.train and not args.detect):
        # Mặc định: chạy toàn bộ
        print("🚀 CHẠY TOÀN BỘ QUY TRÌNH TỰ ĐỘNG")
        trainer.download_dataset(
            roboflow_api_key=args.rf_key,
            roboflow_workspace=args.rf_workspace,
            roboflow_project=args.rf_project,
            roboflow_version=args.rf_version
        )
        
        # Kiểm tra có data không
        train_imgs = list((trainer.dataset_dir / 'train' / 'images').glob('*'))
        if train_imgs:
            model_path = trainer.train_model(epochs=args.epochs, model_size=args.model)
            if model_path:
                trainer.run_detection(model_path=model_path, camera_index=args.camera)
        else:
            print("\n⚠️  CẦN DATASET ĐỂ TRAIN!")
            print("   Đặt ảnh vào helmet_dataset/train/images/ rồi chạy lại.")
            print("   Hoặc chạy: python auto_train.py --download --rf-key YOUR_KEY ...")
    
    else:
        if args.download:
            trainer.download_dataset(
                roboflow_api_key=args.rf_key,
                roboflow_workspace=args.rf_workspace,
                roboflow_project=args.rf_project,
                roboflow_version=args.rf_version
            )
        
        if args.train:
            model_path = trainer.train_model(epochs=args.epochs, model_size=args.model)
            if model_path:
                print(f"\n✅ Train xong! Model: {model_path}")
        
        if args.detect:
            trainer.run_detection(model_path=args.model_path, camera_index=args.camera)


if __name__ == '__main__':
    main()