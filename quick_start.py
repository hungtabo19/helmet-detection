#!/usr/bin/env python3
"""
QUICK START - Chạy ngay lập tức mà không cần config phức tạp
Tự động: tải model -> chạy detection realtime
"""

import cv2
from ultralytics import YOLO


def main():
    print("=" * 60)
    print("QUICK START - HELMET DETECTION YOLOv11")
    print("=" * 60)
    print("\n📦 Đang tải model YOLOv11n...")
    model = YOLO('yolo11n.pt')
    print("✅ Model sẵn sàng!")
    
    print("\n🎥 Mở camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Không thể mở camera!")
        return
    
    print("✅ Camera đã sẵn sàng!")
    print("\n🎯 Đang chạy detection realtime...")
    print("   Nhấn 'q' để thoát")
    print("   Nhấn 's' để chụp ảnh\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect person (class 0 in COCO)
        results = model(frame, verbose=False, classes=[0], conf=0.4)[0]
        
        annotated = frame.copy()
        person_count = 0
        
        for box in results.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_count += 1
            
            # Vẽ box người
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(annotated, f"Person {conf:.2f}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Vùng đầu (ước lượng 1/3 trên cùng của bounding box)
            head_y2 = y1 + (y2 - y1) // 3
            cv2.rectangle(annotated, (x1, y1), (x2, head_y2), (255, 255, 0), 1)
            cv2.putText(annotated, "Head region", (x1, y1 - 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Status
        h, w = annotated.shape[:2]
        if person_count > 0:
            cv2.rectangle(annotated, (0, 0), (w, 80), (0, 165, 255), -1)
            cv2.putText(annotated, f"Detected: {person_count} person(s)", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(annotated, "NOTE: This is DEMO mode - person detection only", (10, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(annotated, "For helmet detection: run 'python auto_train.py --all'", (10, 72),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            cv2.rectangle(annotated, (0, 0), (w, 50), (0, 255, 0), -1)
            cv2.putText(annotated, "No person detected - OK", (10, 32),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        cv2.imshow('Quick Start Helmet Detection (Press q to quit)', annotated)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('quickstart_snapshot.jpg', annotated)
            print("💾 Đã lưu ảnh!")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 Kết thúc!")


if __name__ == '__main__':
    main()