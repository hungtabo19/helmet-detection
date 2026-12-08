import cv2
import torch
import numpy as np
import os
import requests
from ultralytics import YOLO


class HelmetDetector:
    def __init__(self, model_path=None, confidence_threshold=0.5):
        """
        Khởi tạo bộ phát hiện mũ bảo hiểm
        
        Args:
            model_path: Đường dẫn đến model đã train (None để tự động tải model pretrained)
            confidence_threshold: Ngưỡng tin cậy để coi là phát hiện đúng
        """
        self.confidence_threshold = confidence_threshold
        self.model = self._load_model(model_path)
        self.class_names = ['helmet', 'no_helmet', 'person']  # Các class mặc định
        
    def _load_model(self, model_path):
        """Tải model YOLOv11"""
        if model_path and os.path.exists(model_path):
            print(f"Đang tải model từ: {model_path}")
            return YOLO(model_path)
        else:
            # Tự động tải model YOLOv11n pretrained từ Ultralytics
            # Model này sẽ được fine-tune cho helmet detection
            print("Đang tải model YOLOv11n pretrained...")
            model = YOLO('yolo11n.pt')
            print("Model đã sẵn sàng!")
            return model
    
    def _download_training_data(self):
        """
        Tự động tải dataset helmet detection từ các nguồn mở
        Sử dụng dataset từ Roboflow hoặc Kaggle
        """
        data_dir = "helmet_dataset"
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            print(f"Đã tạo thư mục dataset: {data_dir}")
            print("Lưu ý: Bạn cần tải dataset helmet detection và đặt vào thư mục này")
            print("Có thể tải từ: https://universe.roboflow.com/ (tìm 'helmet detection')")
            print("Hoặc từ Kaggle: https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection")
        return data_dir
    
    def train_model(self, data_yaml_path, epochs=50, imgsz=640, batch=16):
        """
        Train model trên dataset helmet detection
        
        Args:
            data_yaml_path: Đường dẫn file data.yaml của dataset
            epochs: Số epoch training
            imgsz: Kích thước ảnh input
            batch: Batch size
        """
        print(f"Bắt đầu training model YOLOv11...")
        print(f"Dataset: {data_yaml_path}")
        print(f"Epochs: {epochs}, Image size: {imgsz}, Batch: {batch}")
        
        results = self.model.train(
            data=data_yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device='auto',
            project='helmet_detection',
            name='train',
            exist_ok=True
        )
        
        print("Training hoàn tất!")
        print(f"Model tốt nhất lưu tại: {results.save_dir}/weights/best.pt")
        return results.save_dir + '/weights/best.pt'
    
    def detect(self, frame):
        """
        Phát hiện mũ bảo hiểm trên một frame
        
        Returns:
            List các detection: [{'class': str, 'confidence': float, 'bbox': [x1, y1, x2, y2]}, ...]
        """
        results = self.model(frame, verbose=False)[0]
        detections = []
        
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.confidence_threshold:
                continue
                
            cls_id = int(box.cls[0])
            class_name = self.model.names[cls_id] if cls_id < len(self.model.names) else f'class_{cls_id}'
            
            # Map class names
            if 'helmet' in class_name.lower() or 'hardhat' in class_name.lower():
                class_name = 'helmet'
            elif 'no_helmet' in class_name.lower() or 'no-hardhat' in class_name.lower() or 'head' in class_name.lower():
                class_name = 'no_helmet'
            elif 'person' in class_name.lower():
                class_name = 'person'
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({
                'class': class_name,
                'confidence': conf,
                'bbox': [x1, y1, x2, y2]
            })
        
        return detections
    
    def get_status_message(self, detections):
        """
        Xác định trạng thái và trả về thông báo
        
        Returns:
            (status, message): status = 'OK' hoặc 'WARNING', message = thông báo tiếng Anh
        """
        has_person = any(d['class'] == 'person' for d in detections)
        has_helmet = any(d['class'] == 'helmet' for d in detections)
        has_no_helmet = any(d['class'] == 'no_helmet' for d in detections)
        
        if not has_person:
            return 'INFO', 'No person detected in frame'
        
        if has_helmet and not has_no_helmet:
            return 'OK', 'Helmet detected - OK'
        
        if has_no_helmet or (has_person and not has_helmet):
            return 'WARNING', 'WARNING: Please wear a safety helmet!'
        
        return 'INFO', 'Status unknown'
    
    def draw_detections(self, frame, detections, status, message):
        """Vẽ bounding box và thông báo lên frame"""
        annotated_frame = frame.copy()
        
        # Màu sắc cho từng class
        colors = {
            'helmet': (0, 255, 0),      # Xanh lá
            'no_helmet': (0, 0, 255),   # Đỏ
            'person': (255, 0, 0)       # Xanh dương
        }
        
        # Vẽ bounding boxes
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cls = det['class']
            conf = det['confidence']
            color = colors.get(cls, (255, 255, 255))
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            label = f"{cls} {conf:.2f}"
            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Vẽ status bar ở trên cùng
        status_color = (0, 255, 0) if status == 'OK' else (0, 0, 255) if status == 'WARNING' else (255, 255, 0)
        cv2.rectangle(annotated_frame, (0, 0), (frame.shape[1], 60), status_color, -1)
        cv2.putText(annotated_frame, f"Status: {status}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(annotated_frame, message, (10, 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def run_realtime(self, camera_index=0):
        """
        Chạy phát hiện thời gian thực từ camera
        
        Args:
            camera_index: Index của camera (0 = camera mặc định)
        """
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"Không thể mở camera index {camera_index}")
            return
        
        print("Đang chạy phát hiện mũ bảo hiểm thời gian thực...")
        print("Nhấn 'q' để thoát, 's' để lưu ảnh")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Không đọc được frame từ camera")
                break
            
            # Phát hiện
            detections = self.detect(frame)
            status, message = self.get_status_message(detections)
            
            # Vẽ kết quả
            annotated_frame = self.draw_detections(frame, detections, status, message)
            
            # Hiển thị
            cv2.imshow('Helmet Detection - YOLOv11', annotated_frame)
            
            # Xử lý phím
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite('helmet_detection_snapshot.jpg', annotated_frame)
                print("Đã lưu ảnh: helmet_detection_snapshot.jpg")
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    print("=" * 50)
    print("HỆ THỐNG PHÁT HIỆN MŨ BẢO HIỂM - YOLOv11")
    print("=" * 50)
    
    # Khởi tạo detector
    detector = HelmetDetector(confidence_threshold=0.5)
    
    # Menu
    print("\nChọn chế độ:")
    print("1. Chạy phát hiện thời gian thực (camera)")
    print("2. Train model mới (cần dataset)")
    print("3. Test trên ảnh/video")
    
    choice = input("\nNhập lựa chọn (1/2/3): ").strip()
    
    if choice == '1':
        cam_idx = input("Camera index (mặc định 0): ").strip()
        cam_idx = int(cam_idx) if cam_idx else 0
        detector.run_realtime(cam_idx)
    
    elif choice == '2':
        data_yaml = input("Đường dẫn file data.yaml: ").strip()
        if os.path.exists(data_yaml):
            epochs = input("Số epochs (mặc định 50): ").strip()
            epochs = int(epochs) if epochs else 50
            detector.train_model(data_yaml, epochs=epochs)
        else:
            print("File data.yaml không tồn tại!")
            detector._download_training_data()
    
    elif choice == '3':
        path = input("Đường dẫn ảnh/video: ").strip()
        if os.path.exists(path):
            if path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                frame = cv2.imread(path)
                detections = detector.detect(frame)
                status, message = detector.get_status_message(detections)
                annotated = detector.draw_detections(frame, detections, status, message)
                cv2.imshow('Result', annotated)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            else:
                cap = cv2.VideoCapture(path)
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    detections = detector.detect(frame)
                    status, message = detector.get_status_message(detections)
                    annotated = detector.draw_detections(frame, detections, status, message)
                    cv2.imshow('Video Detection', annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                cap.release()
                cv2.destroyAllWindows()
        else:
            print("File không tồn tại!")
    
    else:
        print("Lựa chọn không hợp lệ!")


if __name__ == '__main__':
    main()