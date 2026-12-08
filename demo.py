#!/usr/bin/env python3
"""
Demo nhanh: Chạy phát hiện mũ bảo hiểm với model YOLOv11 pretrained
Model pretrained không có class 'helmet' sẵn, nên demo này dùng logic:
- Phát hiện 'person' bằng YOLOv11
- Mô phỏng kiểm tra mũ (cần train model riêng cho production)
"""

import cv2
from ultralytics import YOLO
import numpy as np


def main():
    print("=" * 50)
    print("DEMO PHÁT HIỆN MŨ BẢO HIỂM - YOLOv11")
    print("=" * 50)
    print("\nLưu ý: Model YOLOv11 pretrained chỉ phát hiện 'person'.")
    print("Để phát hiện mũ chính xác, cần train model trên dataset helmet.")
    print("Xem README.md để biết cách train model.\n")
    
    # Tải model YOLOv11n
    print("Đang tải YOLOv11n...")
    model = YOLO('yolo11n.pt')
    print("Model đã sẵn sàng!")
    
    # Mở camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không thể mở camera!")
        return
    
    print("\nĐang chạy demo... Nhấn 'q' để thoát")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Phát hiện person
        results = model(frame, verbose=False, classes=[0])[0]  # class 0 = person
        
        annotated = frame.copy()
        person_count = 0
        
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < 0.5:
                continue
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_count += 1
            
            # Vẽ box người
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(annotated, f"Person {conf:.2f}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # MÔ PHỎNG: Giả lập kiểm tra mũ (random cho demo)
            # Trong thực tế: cần model đã train trên dataset helmet
            import random
            has_helmet = random.choice([True, False])
            
            if has_helmet:
                status_text = "Helmet: OK"
                status_color = (0, 255, 0)
            else:
                status_text = "WARNING: Please wear a safety helmet!"
                status_color = (0, 0, 255)
            
            cv2.putText(annotated, status_text, (x1, y2 + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Status bar
        if person_count > 0:
            cv2.rectangle(annotated, (0, 0), (frame.shape[1], 40), (0, 255, 0), -1)
            cv2.putText(annotated, f"Detected: {person_count} person(s) - DEMO MODE", (10, 28),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.rectangle(annotated, (0, 0), (frame.shape[1], 40), (0, 165, 255), -1)
            cv2.putText(annotated, "No person detected", (10, 28),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.imshow('Helmet Detection Demo (Press q to quit)', annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nDemo kết thúc!")


if __name__ == '__main__':
    main()