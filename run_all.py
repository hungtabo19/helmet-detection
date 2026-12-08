#!/usr/bin/env python3
"""
ALL-IN-ONE: Chạy một lệnh duy nhất để có hệ thống helmet detection hoàn chỉnh
Tự động: Tạo data tổng hợp -> Train YOLOv11 -> Chạy realtime detection
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description):
    """Chạy lệnh và hiển thị tiến trình"""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    print(f"💻 Command: {cmd}")
    
    result = subprocess.run(cmd, shell=True, capture_output=False)
    if result.returncode != 0:
        print(f"❌ LỖI: {description}")
        return False
    print(f"✅ HOÀN TẤT: {description}")
    return True


def check_requirements():
    """Kiểm tra và cài requirements"""
    print("📦 Kiểm tra dependencies...")
    required = ['ultralytics', 'opencv-python', 'torch', 'torchvision', 'numpy', 'PyYAML']
    for pkg in required:
        try:
            __import__(pkg.replace('-', '_'))
        except ImportError:
            print(f"   Cài đặt {pkg}...")
            subprocess.run([sys.executable, '-m', 'pip', 'install', pkg], check=True)
    print("✅ Tất cả dependencies đã sẵn sàng")


def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     ALL-IN-ONE HELMET DETECTION - YOLOv11                   ║
    ║     Tự động: Tạo data -> Train -> Detect                    ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Bước 0: Check requirements
    check_requirements()
    
    # Bước 1: Tạo dataset tổng hợp
    print("\n" + "🎯 BƯỚC 1/3: TẠO DATASET TỔNG HỢP")
    from generate_synthetic_data import SyntheticDataGenerator
    generator = SyntheticDataGenerator("helmet_dataset", num_samples=2000)
    generator.generate_dataset()
    
    # Bước 2: Train model
    print("\n" + "🎯 BƯỚC 2/3: TRAIN YOLOv11")
    from ultralytics import YOLO
    
    data_yaml = "helmet_dataset/data.yaml"
    if not os.path.exists(data_yaml):
        print("❌ Không tìm thấy data.yaml!")
        return
    
    print("📦 Tải YOLOv11n...")
    model = YOLO('yolo11n.pt')
    
    print("🏋️ Bắt đầu training (50 epochs)...")
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        device='auto',
        project='runs',
        name='helmet_train',
        exist_ok=True,
        patience=15,
        save=True,
        plots=True,
        verbose=True
    )
    
    best_model = "runs/helmet_train/weights/best.pt"
    print(f"\n✅ TRAIN XONG! Model: {best_model}")
    
    # Bước 3: Chạy detection realtime
    print("\n" + "🎯 BƯỚC 3/3: CHẠY REALTIME DETECTION")
    print("🎥 Mở camera... Nhấn 'q' để thoát")
    
    import cv2
    detector = YOLO(best_model)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Không mở được camera!")
        return
    
    # Class names mapping
    helmet_keywords = ['helmet', 'hardhat', 'hard_hat']
    no_helmet_keywords = ['no_helmet', 'no_hardhat', 'head']
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = detector(frame, verbose=False, conf=0.35)[0]
        annotated = frame.copy()
        detections = []
        
        for box in results.boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = detector.names[cls_id].lower()
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Classify
            is_helmet = any(k in cls_name for k in helmet_keywords)
            is_no_helmet = any(k in cls_name for k in no_helmet_keywords)
            is_person = 'person' in cls_name
            
            if is_helmet:
                label, color = 'HELMET', (0, 255, 0)
            elif is_no_helmet:
                label, color = 'NO_HELMET', (0, 0, 255)
            elif is_person:
                label, color = 'PERSON', (255, 0, 0)
            else:
                label, color = cls_name.upper(), (255, 255, 0)
            
            detections.append({'label': label, 'bbox': (x1, y1, x2, y2)})
            
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Status logic
        has_person = any(d['label'] == 'PERSON' for d in detections)
        has_helmet = any(d['label'] == 'HELMET' for d in detections)
        has_no_helmet = any(d['label'] == 'NO_HELMET' for d in detections)
        
        if not has_person:
            status, msg, color = "NO PERSON", "No person detected", (0, 165, 255)
        elif has_helmet and not has_no_helmet:
            status, msg, color = "OK", "Helmet detected - OK", (0, 255, 0)
        else:
            status, msg, color = "WARNING", "WARNING: Please wear a safety helmet!", (0, 0, 255)
        
        # Status bar
        h, w = annotated.shape[:2]
        cv2.rectangle(annotated, (0, 0), (w, 70), color, -1)
        cv2.putText(annotated, f"Status: {status}", (15, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        cv2.putText(annotated, msg, (15, 62),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Helmet Detection - YOLOv11 (Press q to quit)', annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n🎉 HOÀN TẤT TOÀN BỘ QUY TRÌNH!")


if __name__ == '__main__':
    main()