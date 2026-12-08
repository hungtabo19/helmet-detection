#!/usr/bin/env python3
"""
Tự động tải ảnh thật từ Google Images (duckduckgo search) về thư mục helmet_dataset
Không cần API key
"""

import os
import sys
import time
import urllib.request
import json
import re
from pathlib import Path


def download_images_ddg(keywords, max_images=50, output_dir="helmet_dataset/downloaded"):
    """
    Tải ảnh từ DuckDuckGo Image Search (Google alternative, không bị chặn API)
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    
    print(f"🔍 Đang tìm kiếm ảnh cho từ khóa: '{keywords}'...")
    
    # 1. Lấy token vqd từ DuckDuckGo
    search_url = f"https://duckduckgo.com/?q={urllib.parse.quote(keywords)}"
    req = urllib.request.Request(search_url, headers=headers)
    
    try:
        with urllib.request.urlopen(req) as response:
            html = response.read().decode('utf-8')
            vqd_match = re.search(r'vqd=([\d-]+)\&', html)
            if not vqd_match:
                vqd_match = re.search(r'vqd="([\d-]+)"', html)
            
            if not vqd_match:
                print("❌ Không lấy được token tìm kiếm. Thử dùng keyword khác.")
                return 0
            vqd = vqd_match.group(1)
    except Exception as e:
        print(f"❌ Lỗi kết nối tìm kiếm: {e}")
        return 0

    # 2. Lấy danh sách URL ảnh
    image_api_url = f"https://duckduckgo.com/i.js?q={urllib.parse.quote(keywords)}&o=json&vqd={vqd}"
    req_api = urllib.request.Request(image_api_url, headers=headers)
    
    image_urls = []
    try:
        with urllib.request.urlopen(req_api) as response:
            data = json.loads(response.read().decode('utf-8'))
            results = data.get('results', [])
            for r in results:
                image_urls.append(r.get('image'))
                if len(image_urls) >= max_images:
                    break
    except Exception as e:
        print(f"❌ Lỗi lấy danh sách ảnh: {e}")
        return 0

    print(f"📸 Tìm thấy {len(image_urls)} ảnh. Đang tải về...")
    
    # 3. Tải từng ảnh về thư mục
    count = 0
    safe_keyword = re.sub(r'[^\w\-_]', '_', keywords)
    
    for i, url in enumerate(image_urls):
        if not url:
            continue
        try:
            # Tạo request với timeout 5 giây
            req_img = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req_img, timeout=5) as resp:
                img_data = resp.read()
                
                # Bỏ qua file quá nhỏ (< 5KB)
                if len(img_data) < 5000:
                    continue
                    
                ext = ".jpg"
                if url.lower().endswith(".png"): ext = ".png"
                elif url.lower().endswith(".jpeg"): ext = ".jpeg"
                
                file_path = out_path / f"{safe_keyword}_{i+1:03d}{ext}"
                with open(file_path, "wb") as f:
                    f.write(img_data)
                
                count += 1
                print(f"   [+] Đã tải ({count}/{max_images}): {file_path.name}")
        except Exception:
            # Bỏ qua các link lỗi / timeout
            continue
            
    print(f"✅ Hoàn tất! Đã tải {count} ảnh thực tế vào thư mục: {out_path}\n")
    return count


def auto_download_all_helmet_data(images_per_keyword=30):
    """
    Tải ảnh tự động cho các lớp helmet, no_helmet và person
    """
    print("=" * 60)
    print("🚀 TỰ ĐỘNG TẢI ẢNH THỰC TẾ CHO DATASET")
    print("=" * 60)
    
    keywords_helmet = [
        "person wearing motor helmet riding motorcycle",
        "worker wearing safety helmet hardhat",
        "cyclist wearing helmet"
    ]
    
    keywords_no_helmet = [
        "person riding motorbike without helmet head",
        "construction worker without hardhat head",
        "person head bare head"
    ]
    
    print("\n--- 1. TẢI ẢNH CÓ MŨ BẢO HIỂM (HELMET) ---")
    total_helmet = 0
    for kw in keywords_helmet:
        total_helmet += download_images_ddg(kw, max_images=images_per_keyword, output_dir="helmet_dataset/train/images")
        
    print("\n--- 2. TẢI ẢNH KHÔNG CÓ MŨ BẢO HIỂM (NO HELMET) ---")
    total_no_helmet = 0
    for kw in keywords_no_helmet:
        total_no_helmet += download_images_ddg(kw, max_images=images_per_keyword, output_dir="helmet_dataset/train/images")

    print(f"\n🎉 TỔNG KẾT: Đã tự động tải tổng cộng {total_helmet + total_no_helmet} ảnh thật vào thư mục helmet_dataset/train/images/")
    print("💡 Bây giờ bạn có thể dùng các ảnh này để huấn luyện YOLOv11!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Tải ảnh từ Google/DuckDuckGo vào dataset")
    parser.add_argument("--query", type=str, help="Từ khóa tìm kiếm ảnh")
    parser.add_argument("--count", type=int, default=30, help="Số lượng ảnh mỗi từ khóa")
    args = parser.parse_args()
    
    if args.query:
        download_images_ddg(args.query, max_images=args.count, output_dir="helmet_dataset/train/images")
    else:
        auto_download_all_helmet_data(images_per_keyword=args.count)