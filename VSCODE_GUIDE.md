# 🎯 HƯỚNG DẪN CHẠY TRÊN VISUAL STUDIO CODE

## 📋 TỔNG QUAN
Project đã cấu hình sẵn cho VS Code:
- **Virtual Environment** tự động kích hoạt
- **Launch configurations** (F5) cho mọi chế độ
- **Tasks** (Ctrl+Shift+P → Tasks) cho các tác vụ build/train
- **Settings** tối ưu cho Python + YOLOv11

---

## 🚀 BƯỚC 1: MỞ PROJECT TRONG VS CODE

### Cách A: Mở folder
```
File → Open Folder → Chọn: helmet-detection
```

### Cách B: Dùng workspace file (khuyên dùng)
```
File → Open Workspace from File → Chọn: helmet-detection.code-workspace
```

### Cách C: Command line
```cmd
code helmet-detection
```

---

## 🔧 BƯỚC 2: THIẾT LẬP VIRTUAL ENVIRONMENT

### Option 1: Dùng Task (Khuyên dùng)
```
Ctrl+Shift+P → Tasks: Run Task → 🔧 Setup Virtual Environment
```
→ Tự động tạo `venv/`, cài `requirements.txt`, kích hoạt terminal.

### Option 2: Terminal thủ công
```bash
# Trong VS Code Terminal (Ctrl+`):
# Command Prompt:
setup_venv.bat

# PowerShell:
PowerShell -ExecutionPolicy Bypass -File setup_venv.ps1
```

### Option 3: Chỉ cài requirements (nếu venv đã có)
```
Ctrl+Shift+P → Tasks: Run Task → 📦 Install Requirements
```

---

## ▶️ BƯỚC 3: CHẠY CHƯƠNG TRÌNH (F5)

### Chọn chế độ chạy:
```
Run and Debug (Ctrl+Shift+D) → Chọn từ dropdown:
```

| Cấu hình | Mô tả |
|----------|-------|
| 🚀 **Run All (Auto: Data + Train + Detect)** | **TOÀN TỰ ĐỘNG** - Tạo data 2000 samples → Train 50 epochs → Chạy camera |
| 🎨 **Generate Synthetic Data Only** | Chỉ tạo dataset tổng hợp |
| 🏋️ **Train Model Only** | Chỉ train (cần data sẵn) |
| 🎥 **Detect Only (Best Model)** | Chỉ chạy camera với model `best.pt` |
| ⚡ **Quick Start (Demo - Person Only)** | Demo nhanh, chỉ detect person (pretrained) |
| 🎯 **Helmet Detector (Interactive Menu)** | Menu 3 chế độ gốc |

### Nhấn **F5** để chạy!

---

## 📦 CÁC TASK CÓ SẴN (Ctrl+Shift+P → Tasks: Run Task)

| Task | Chức năng |
|------|-----------|
| 🔧 Setup Virtual Environment | Tạo venv + cài requirements |
| 📦 Install Requirements | Cài dependencies |
| 🎨 Generate Synthetic Data | Tạo 2000 samples train/val |
| 🏋️ Train YOLOv11n (50 epochs) | Train model |
| 🎥 Run Detection (Best Model) | Chạy camera realtime |
| 🚀 Run All (Data + Train + Detect) | Toàn bộ pipeline |
| 🧹 Clean Build Artifacts | Xóa runs/, dataset/, cache |

---

## 🖥️ TERMINAL TỰ ĐỘNG KÍCH HOẠT VENV

VS Code đã cấu hình terminal tự động activate venv:

**Command Prompt (mặc định):**
```
Settings: terminal.integrated.profiles.windows.Command Prompt
Args: ["/k", "${workspaceFolder}/venv/Scripts/activate.bat"]
```

**PowerShell:**
```
Args: ["-NoExit", "-Command", "& '{workspaceFolder}/venv/Scripts/Activate.ps1'"]
```

Khi mở Terminal (`Ctrl+` `) → Đã ở trong `(venv)` environment.

---

## 🐛 DEBUG VÀ TROUBLESHOOTING

### 1. Chọn interpreter đúng
```
Ctrl+Shift+P → Python: Select Interpreter → Chọn: ./venv/Scripts/python.exe
```
Hoặc VS Code tự động nhận từ `.vscode/settings.json`.

### 2. Camera không mở được
- Kiểm tra webcam có bị app khác chiếm dụng không
- Thử đổi camera index trong code: `cv2.VideoCapture(1)` hoặc `2`
- Windows: Settings → Privacy → Camera → Allow apps

### 3. Lỗi "Module not found" (ultralytics, cv2, torch)
```bash
# Trong terminal VS Code (đã activate venv):
pip install -r requirements.txt
```

### 4. Lỗi PyTorch CUDA
```bash
# Cài phiên bản CPU only (nếu không có GPU NVIDIA):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Hoặc CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 5. Terminal PowerShell báo lỗi ExecutionPolicy
```
File -> Preferences -> Settings → Tìm: terminal.integrated.shellArgs.windows
Thêm: "-ExecutionPolicy", "Bypass"
```
Hoặc chạy command:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 6. Màn hình camera không hiện / Treo
- Nhấn `q` trên cửa sổ camera để thoát
- Kiểm tra `cv2.imshow` có bị block bởi antivirus không
- Thử chạy trên terminal ngoài VS Code để so sánh

---

## 🎯 WORKFLOW KHUYẾN NGHỊ

### Lần đầu tiên:
```
1. Mở folder trong VS Code
2. Ctrl+Shift+P → Tasks: Run Task → 🔧 Setup Virtual Environment
3. Đợi xong → F5 → Chọn 🚀 Run All (Auto: Data + Train + Detect)
```

### Lần sau (đã có venv + model):
```
1. Mở VS Code (tự động activate venv)
2. F5 → Chọn 🎥 Detect Only (Best Model) → Chạy camera ngay
```

### Muốn train lại với config khác:
```
1. Ctrl+Shift+P → Tasks: Run Task → 🎨 Generate Synthetic Data (tuỳ chỉnh samples)
2. Ctrl+Shift+P → Tasks: Run Task → 🏋️ Train YOLOv11n (tuỳ chỉnh epochs/model)
3. F5 → 🎥 Detect Only
```

---

## 📁 CẤU TRÚC FILE VS CODE

```
helmet-detection/
├── .vscode/
│   ├── settings.json        # Cấu hình Python, terminal, formatter
│   ├── launch.json          # 6 cấu hình Debug (F5)
│   ├── tasks.json           # 7 Tasks build/train/clean
│   └── helmet-detection.code-workspace  # Workspace file
├── venv/                    # Tự tạo sau khi setup
├── runs/                    # Tự tạo sau khi train (YOLO output)
├── helmet_dataset/          # Tự tạo sau khi generate data
└── *.py                     # Source code
```

---

## ⌨️ PHÍM TẮT HỮU ÍCH

| Phím | Chức năng |
|------|-----------|
| `F5` | Chạy Debug (chọn config từ launch.json) |
| `Ctrl+F5` | Chạy không Debug |
| `Ctrl+Shift+D` | Mở panel Run and Debug |
| `Ctrl+Shift+P` | Command Palette |
| `Ctrl+Shift+P → Tasks: Run Task` | Chạy Task |
| `Ctrl+` ` | Mở/đóng Terminal |
| `Ctrl+Shift+` ` | Mở Terminal mới |
| `F9` | Toggle breakpoint |
| `F10` | Step over (debug) |
| `F11` | Step into (debug) |

---

## 🎉 KẾT QUẢ MONG ĐỢI

Khi chạy thành công (`F5` → 🚀 Run All):

1. **Terminal hiển thị:** Tạo data → Train epochs → mAP metrics
2. **Cửa sổ camera bật lên:** Hiển thị realtime detection
3. **Trạng thái:**
   - 🟢 **OK** + `"Helmet detected - OK"` (có mũ)
   - 🔴 **WARNING** + `"WARNING: Please wear a safety helmet!"` (không mũ)
   - 🟠 **NO PERSON** + `"No person detected"` (không thấy người)

**Nhấn `q` trên cửa sổ camera để dừng.**

---

## 🔗 LINKS
- Repository: https://github.com/hungtabo19/helmet-detection
- YOLOv11 Docs: https://docs.ultralytics.com
- VS Code Python: https://code.visualstudio.com/docs/languages/python