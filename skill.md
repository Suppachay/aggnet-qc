---
name: aggregate-qc-ai
description: |
  ใช้ skill นี้สำหรับทุก task ที่เกี่ยวข้องกับโปรเจค AI สำหรับ QC มวลรวมหยาบ (coarse aggregate / หินก่อสร้าง) โดยใช้ภาพถ่ายหินในการ predict %Passing จาก ASTM Sieve Analysis ตั้งแต่ data preparation, model training (PyTorch), inference, ไปจนถึง evaluation และ grading curve report.

  Trigger เสมอเมื่อ user พูดถึง: หินก่อสร้าง, มวลรวมหยาบ, sieve analysis, %Passing, ตะแกรง, grading curve, aggregate QC, AggNet, sample image + weight prediction, หรือ task ใดๆ ที่เกี่ยวกับโปรเจคนี้
---

# Aggregate QC AI — SKILL.md

## บริบทโปรเจค

เป้าหมายคือให้ AI สามารถ predict **%Passing** ผ่านตะแกรง 7 ขนาด (1", 3/4", 1/2", 3/8", #4, #8, Pan) จาก:

- **Input**: ภาพถ่ายตัวอย่างหิน 1 ใบ (single image) + น้ำหนักตัวอย่าง (weight_g, หน่วย g)
- **Output**: %Passing ทั้ง 7 ค่า (regression, ค่า 0–100 แต่ละช่อง)

**หมายเหตุ Dataset3:** ตัด `1inch` ออกเพราะ = 100% ทุก sample → model จึง predict จริง 6 sieve (3/4", 1/2", 3/8", #4, #8, Pan)

> **📋 ดู [`guideline_sample_preparation.md`](guideline_sample_preparation.md)** สำหรับแนวทางการเตรียมตัวอย่างหินตาม ASTM C136/C702 — ทั้งฉบับ train model (เข้มงวด) และฉบับใช้งาน Web App (ผู้ใช้ทั่วไป) — รวมข้อสังเกตสำคัญว่าน้ำหนักตัวอย่างปัจจุบัน (400–900g) ต่ำกว่าเกณฑ์ขั้นต่ำ ASTM ทุกประเภท ซึ่งอาจเป็นส่วนหนึ่งของสาเหตุที่ 1/2"/3/8" ยัง MAE สูง

**Aggregate Type ที่รองรับ (2026-06-25):**
- `Aggregate 3_4inch` → Model A (6 sieves) — CBAM + Multi-Task
- `Aggregate 3_8inch` → Model B (3 sieves: No4/No8/Pan, hardcode 3/4"=0, 1/2"=100, 3/8"≈99.7) — CBAM only
- `Aggregate 1 inch`  → Model C (รอข้อมูล ≥ 4 samples จึงจะ train ได้)

---

## โค้ดปัจจุบัน: `aggnet_dataset4.py` (ตั้งแต่ 2026-10-11)

**Path:** `/workspace/AggNet/code/aggnet_dataset4.py`
**Dataset:** `/workspace/AggNet/data/dataset4/`
**Splits:** `/workspace/AggNet/data/dataset4/splits.json`
**Output:** `/workspace/AggNet/outputs/dataset4/`
**Models:** `/workspace/AggNet/models/dataset4/`

> (Dataset3 script ยังอยู่ที่ `code/aggnet_dataset3.py` ใช้ path `data/dataset3/` เหมือนเดิม)

> **หมายเหตุ (2026-07-19):** เปลี่ยน root path จาก `/root/AggNet` → `/workspace/AggNet` เพราะย้ายแพลตฟอร์ม — ดู [Environment & Workflow](#environment--workflow-2026-07-19) ด้านล่าง

### Configuration หลัก (ณ 2026-06-25)

| Parameter | ค่า | หมายเหตุ |
|-----------|-----|----------|
| `BATCH_SIZE` | 8 | |
| `MAX_EPOCHS` | 500 | early stopping ช่วย |
| `PATIENCE` | 60 | |
| `WEIGHT_DECAY` | 1e-3 | |
| `WEIGHT_MIN/MAX` | 400–900g | range normalize weight |
| `FREEZE_EPOCHS` | 30 | Phase 1: train head only |
| `LR_HEAD` | 3e-4 | Phase 1 LR |
| `LR_FINETUNE` | 2e-5 | Phase 2 LR |

### Data Split (splits.json) — 5-Fold CV ตั้งแต่ 2026-08-15

> เปลี่ยนจาก single train/val/test split เป็น **5-fold CV** เพราะ val set เดิมเล็กเกินไป (Model A ~27 samples) ทำให้ metric แกว่งสูง แยกไม่ออกว่าการเปลี่ยนแปลงช่วยจริงหรือ noise

| Set | สัดส่วน | หมายเหตุ |
|-----|---------|----------|
| Test | 10% | **held out ไม่ใช้เลยตลอด CV** — evaluate ครั้งเดียวตอนจบด้วย final model |
| Pool (train+val) | 90% | แบ่งเป็น **5 fold** (source-aware round-robin) — วนแต่ละ fold เป็น val ที่เหลือเป็น train |

`splits.json` โครงสร้างใหม่: `{model_key: {"test": [...], "folds": [[...] × 5]}}` (เดิมคือ `{train, val, test}`) — สร้างโดย `code/make_splits.py`

**Training flow (`train_kfold()` ใน `aggnet_dataset3.py`):**
1. วน 5 fold (แต่ละ fold = model ใหม่, two-phase training เดิมแบบมี early stopping จาก val ของ fold นั้น)
2. รายงาน CV metric เป็น mean ± std ข้าม 5 fold (ตัวเลขที่เชื่อถือได้กว่า single val)
3. Retrain final model บน **full pool** (ไม่มี val set) ด้วย Phase 2 epoch = median ของ best epoch จากแต่ละ fold
4. Evaluate final model บน test set **ครั้งเดียว** → ผลที่ deploy จริง
5. บันทึกเป็นชื่อไฟล์เดิม (`aggnet_34_best.pth`/`aggnet_38_best.pth`) — `app_aggnet_qc.py` ไม่ต้องแก้อะไร

### Architecture: EfficientNet-B0 + CBAM + Multi-Task (ตั้งแต่ Run 08)

```
Image (224×224×3)
    ↓
EfficientNet-B0 features (pretrained ImageNet)
    ↓
CBAM (Channel Attention + Spatial Attention)   ← NEW: โฟกัสบริเวณสำคัญในภาพ
    ↓ AdaptiveAvgPool
1280-dim feature
    ↓ concat
[weight_norm(1) + agg_type_code(1)] = scalar(2-dim)
    ↓ 1282-dim fusion
    ├── Head A: %Passing (primary)
    │   Linear(1282→256) → ReLU → Dropout(0.3)
    │   Linear(256→64)   → ReLU
    │   Linear(64→n_sieves) → Sigmoid
    │
    ├── Head B: Gradation Class (auxiliary)         ← NEW: coarse/medium/fine
    │   Linear(1282→64) → ReLU → Dropout(0.2)
    │   Linear(64→3)    → CrossEntropy
    │
    └── Head C: Production Ratio (auxiliary)        ← NEW: % retain on 1/2" and 3/8"
        Linear(1282→64) → ReLU → Dropout(0.2)
        Linear(64→2)    → Sigmoid
```

**CBAM (Convolutional Block Attention Module):**
- **Channel Attention**: Squeeze-Excitation style — เรียนรู้ว่า feature channel ไหนสำคัญ (เช่น texture vs color)
- **Spatial Attention**: เรียนรู้ว่าตำแหน่งไหนในภาพสำคัญ (เช่น บริเวณเม็ดเล็ก vs เม็ดใหญ่)
- เพิ่ม parameter เพียง ~206K (5% ของ total)

**Multi-Task Learning (Model A เท่านั้น):**
- **Gradation Class**: coarse (1/2"<30%) / medium (30-55%) / fine (>55%) — บังคับ backbone เรียนรู้ขอบเขตที่ชัดเจน
- **Production Ratio**: % retain on 1/2" and 3/8" — บังคับเรียนรู้ความสัมพันธ์ระหว่าง sieve
- Loss: `L_passing + 0.3 × L_gradation + 0.3 × L_production`

**Two-Phase Training:**
- **Phase 1** (`FREEZE_EPOCHS=30`): Freeze backbone → train CBAM + heads only (LR=3e-4)
- **Phase 2** (ต่อจาก Phase 1): Partial unfreeze (last 2 EfficientNet blocks + CBAM + heads) → fine-tune (LR=2e-5)

**Aggregate type encoding:** `{'Aggregate 3_4inch': 0.0, 'Aggregate 3_8inch': 1.0, 'Aggregate 1 inch': 2.0}`

### Architecture ก่อนหน้า (เลิกใช้แล้ว)

1. **AggNet Custom CNN** (Run 01–04): scratch CNN, 128-dim, ไม่มี pretrained → predict ค่าเฉลี่ย
2. **EfficientNet-B0 + GAP** (Run 05–07): pretrained backbone, ไม่มี attention → underfitting บน 1/2", 3/8"

### SIEVE_COLS แยกตาม model

| Model | Filter | SIEVE_COLS | Model File |
|-------|--------|-----------|------------|
| A | `Aggregate 3_4inch` | `['3_4inch','1_2inch','3_8inch','No4','No8','Pan']` | `aggnet_34_best.pth` |
| B | `Aggregate 3_8inch` | `['No4','No8','Pan']` | `aggnet_38_best.pth` |
| C | `Aggregate 1 inch`  | `['3_4inch','1_2inch','3_8inch','No4','No8','Pan']` | `aggnet_1inch_best.pth` |

### Duplicate Detection (auto)

`clean_duplicates()` เรียกอัตโนมัติใน `load_records()` ทุกครั้ง:
- ตรวจ label ซ้ำทุก sieve column ภายใน agg_type เดียวกัน
- keep first occurrence, drop rest พร้อม warning
- **Dataset3 (2026-06-25):** ตัดออก 2 samples (093=051, 132=049) → เหลือ **145 samples**
- **Dataset3 (2026-07-19):** เก็บข้อมูลเพิ่มระหว่างย้ายแพลตฟอร์ม 237 samples ดิบ → เหลือ **235 samples** หลัง clean
- **Dataset3 (2026-08-15):** เก็บเพิ่มอีก 345 samples ดิบ → เหลือ **339 samples** หลัง clean (3_4inch: 236, 3_8inch: 102, 1inch: 1) — ดูตาราง Dataset ด้านล่าง (อัปเดตแล้ว) — เจอ label ซ้ำใหม่ 4 คู่ (240,259,344,345) ที่ยังไม่ confirm กับทีมเก็บข้อมูล ดู `experiment_log.md` Session 5

---

## Dataset (อัปเดตล่าสุด 2026-10-11)

> 145 (2026-06-25) → 235 (2026-07-19) → 339 (2026-08-15) → **469 samples หลัง clean (2026-10-11, dataset4)** — `splits.json` สร้างด้วย `code/make_splits.py` เป็น test (held out) + 5-fold pool

### Dataset3 (สำหรับ Run 01–10)
| ประเภท | จำนวน (หลัง clean) | Split (test / 5-fold pool) |
|--------|-------------------|----------------------|
| Aggregate 3_4inch | **236 samples** | test=18, folds=[45,41,46,42,44] |
| Aggregate 3_8inch | **102 samples** | test=9, folds=[19,19,19,19,17] |
| Aggregate 1 inch  | **1 sample** | รอข้อมูลเพิ่ม (ยังต้อง ≥7 ถึงจะ train ได้ตาม K_FOLDS+2) |
| **รวม** | **339 samples** | |

### Dataset4 (สำหรับ Run 11 เป็นต้นไป — 2026-10-11)
| ประเภท | จำนวน (หลัง clean) | Split (test / 5-fold pool) |
|--------|-------------------|----------------------|
| Aggregate 3_4inch | **333 samples** | test=26, folds=[61,64,63,60,59] |
| Aggregate 3_8inch | **135 samples** | test=12, folds=[25,25,25,24,24] |
| Aggregate 1 inch  | **1 sample** | skip (too few) |
| **รวม** | **469 samples** | |

- ขาดภาพ: Sample_330, Sample_354, Sample_421 (มี label แต่ไม่มีไฟล์ → drop ออก)
- Script: `code/aggnet_dataset4.py` (copy ของ dataset3 เปลี่ยน path เป็น `data/dataset4`)
- รูปภาพบน Marimo: upload ผ่าน Google Drive → gdown (ไม่ track ผ่าน git เพราะ ~630MB)

### Production Ratio Analysis (Model A — % Individual Retain)

| Sieve | ASTM Range | Control Range | Data Mean | % In ASTM |
|-------|-----------|--------------|-----------|-----------|
| Retain 3/4" | 25–45% | 35–43% | 12.0% (std 9.1) | 6.7% |
| Retain 1/2" | 20–35% | 29–35% | 46.7% (std 13.3) | 18.3% |
| Retain 3/8" | 20–55% | 25–33% | 20.2% (std 6.2) | 55.8% |

**0% ของ samples ผ่าน ASTM ครบทั้ง 3 sieve** — ข้อมูลจริงในตลาดเกือบไม่มีที่ production ratio สมดุลตามมาตรฐาน

### %Passing Statistics (Model A)

| Sieve | Mean | Std | Min | Max |
|-------|------|-----|-----|-----|
| 3/4" | 87.8 | 9.3 | 53.3 | 99.4 |
| 1/2" | 41.1 | 17.9 | 5.6 | 90.0 |
| 3/8" | 20.9 | 14.5 | 1.2 | 53.8 |
| No4 | 2.6 | 4.7 | 0.04 | 24.8 |
| No8 | 1.3 | 2.5 | 0.02 | 15.0 |
| Pan | 0.0 | 0.0 | 0.0 | 0.0 |

### Loss Function: `MultiTaskLoss` (Model A) / `MonotonicMSELoss` (Model B)

```python
# MultiTaskLoss (Model A)
loss = MonotonicMSE(passing_pred, target)
     + 0.3 × CrossEntropy(grad_logits, grad_class)
     + 0.3 × MSE(prod_pred, prod_target)

# MonotonicMSELoss
loss = MSE(pred, target) + 0.5 × mean(clamp(pred[:,i+1] - pred[:,i], min=0)²)
```

### Data Augmentation (train)

RandomHFlip, RandomVFlip, RandomRotation(20°), RandomResizedCrop(scale=0.75–1.0),
ColorJitter(b=0.5,c=0.5,s=0.4,h=0.15), RandomGrayscale(p=0.15),
GaussianBlur, RandomErasing(p=0.3)

### Dataset Format (labels.csv)

```
sample_id, 1inch, 3_4inch, 1_2inch, 3_8inch, No4, No8, Pan, weight_g, Aggregate Type, Source, Tested Date
1, 100.0, 76.03, 22.45, 8.37, 0.36, 0.32, 0.0, 500, Aggregate 3_4inch, ART CONCRETE, 30/9/2025
```

Image naming: `sample_id=1` → `Sample_001.jpg`

### Metrics ที่ใช้

| Metric | ความหมาย |
|--------|----------|
| MAE (%) | error เฉลี่ยทุก sieve-sample |
| Per-sieve Accuracy (±5%) | % cell ที่ error ≤ 5% |
| Sample Accuracy (±5%) | % sample ที่ผ่านทุกตะแกรง (QC pass/fail) |
| R² (3/4"–3/8") | เฉพาะ 3 sieve ใหญ่ที่มี variance สูงพอ |

### Output Files

| ไฟล์ | หน้าที่ |
|------|---------|
| `models/dataset3/aggnet_34_best.pth` | best weights — Model A (3_4inch) |
| `models/dataset3/aggnet_38_best.pth` | best weights — Model B (3_8inch) |
| `outputs/dataset3/history_3_4.png` | train/val loss curve — Model A |
| `outputs/dataset3/history_3_8.png` | train/val loss curve — Model B |
| `outputs/dataset3/metrics_summary_val.png` | MAE / R² / Accuracy per sieve (val) |
| `outputs/dataset3/metrics_summary_test.png` | MAE / R² / Accuracy per sieve (test) |
| `outputs/dataset3/gradation_val.png` | predicted vs actual curves (val) |
| `outputs/dataset3/gradation_test.png` | predicted vs actual curves (test) |

---

## Dataset Structure

```
/workspace/AggNet/
├── code/
│   ├── aggnet_dataset3.py          ← script หลัก (CBAM + Multi-Task, train_kfold(), splits.json)
│   ├── aggnet_dataset4.py          ← script dataset4 (path data/dataset4/, models/dataset4/)
│   ├── make_splits.py              ← สร้าง splits.json ใหม่ (รันเมื่อ dataset เปลี่ยนขนาด)
│   ├── validate_dataset.py         ← QC labels.csv (missing values, duplicate label, missing image ฯลฯ)
│   ├── export_labels_from_db.py    ← ดึง label_json+ภาพจาก DB → labels.csv (สำหรับ retrain)
│   ├── aggnet_single_image.py      ← script เก่า (single-image)
│   ├── aggnet_multiview.py         ← script เก่า (multi-view)
│   ├── app_aggnet_qc.py            ← Web App Flask (port 5000) — ใช้ CBAM+MT model
│   └── db.py                       ← Database layer (Supabase PostgreSQL)
├── data/
│   ├── dataset3/                ← 339 samples + labels.csv + splits.json (ปัจจุบัน) — ⚠️ ไม่ track ผ่าน git ยกเว้น splits.json
│   ├── source_split/            ← images จัดเป็น Model_A/B/C × train/val/test
│   ├── dataset_single/          ← 143 samples (Dataset เดิม)
│   └── dataset_multiview/       ← 21 samples × 3 views
├── models/
│   ├── dataset3/                ← aggnet_34_best.pth, aggnet_38_best.pth
│   ├── single/                  ← aggnet_single_best.pth
│   └── multiview/               ← aggnet_multiview_best.pth
├── outputs/
│   ├── dataset3/                ← PNG plots (val + test)
│   ├── single/                  ← PNG plots
│   └── multiview/               ← PNG plots
├── test_set/                    ← test_stone.jpg
├── skill.md
└── experiment_log.md
```

---

## Quick Start

```python
# Train (reads splits.json automatically, runs 5-fold CV + final retrain per model)
python /workspace/AggNet/code/aggnet_dataset3.py

# Regenerate splits.json after adding new data
python /workspace/AggNet/code/make_splits.py

# QC labels.csv before adding to dataset
python /workspace/AggNet/code/validate_dataset.py

# Web App (CBAM + Multi-Task model)
python /workspace/AggNet/code/app_aggnet_qc.py   # http://0.0.0.0:5000

# Inference (uncomment ใน __main__)
result = predict(
    image_path  = "/workspace/AggNet/data/dataset3/Sample_006.jpg",
    weight_g    = 620,
    source_name = "ART CONCRETE COMPANY LIMITED"
)
```

---

## Environment & Workflow (2026-07-19)

**เปลี่ยนแพลตฟอร์ม:** SSH เข้าเซิร์ฟเวอร์เดิม (`/root/AggNet`) ใช้ไม่ได้แล้ว → ย้ายมาใช้ **RAILAB Marimo Notebook Platform** (`https://railab.raikmitl.com/notebook/files`) แทน — root path จึงเปลี่ยนเป็น **`/workspace/AggNet`**

### สถาปัตยกรรมการเข้าถึงไฟล์

| ที่เก็บ | Path | เข้าถึงยังไง |
|---|---|---|
| Local (VS Code) | `D:\KMITL-ROI\Project\AI for Gradation Analysis\AggNet\` | แก้โค้ดที่นี่ |
| GitHub (private repo) | `https://github.com/Suppachay/aggnet-qc.git` | ตัวกลาง sync — **track เฉพาะ `code/*.py` + `*.md`** (ดู `.gitignore`) |
| Marimo (`/workspace/AggNet`) | `/workspace/AggNet/` | รัน training/inference จริง — `data/`, `models/`, `outputs/` ไม่ผ่าน git (ใหญ่เกินไป, อัปโหลดตรงผ่าน Marimo file manager) |

**เหตุผลที่ใช้ git แทน SSH:** Marimo ไม่มี terminal/SSH ตรง มีแต่ notebook cell ที่รัน Python ได้ — ใช้ `subprocess` ยิง `git pull` แทนการ SSH เข้าไปแก้ไฟล์ตรงๆ ทำให้ไม่ต้อง download–edit–upload zip ทุกครั้งที่แก้โค้ด (เดิม zip เต็ม ~500MB)

### Workflow ปกติ

**Local:**
```powershell
git add -A && git commit -m "..." && git push
```

**Marimo (`My Session`, Python cell):**
```python
import subprocess
def run(cmd):
    r = subprocess.run(["bash","-lc", cmd], capture_output=True, text=True)
    print("OUT:", r.stdout, "\nERR:", r.stderr)
    return r

run("cd /workspace/AggNet && git pull")
run("cd /workspace/AggNet && python code/aggnet_dataset3.py")
```

⚠️ **Marimo quirk:** เป็น reactive notebook (ต่างจาก Jupyter) — ตัวแปร/ฟังก์ชันชื่อเดียวกัน (เช่น `import subprocess`, `def run`) นิยามซ้ำได้แค่ 1 cell เท่านั้นทั้ง notebook ถ้า error "redefines variables from other cells" ให้ลบ import/def ที่ซ้ำออกจาก cell ใหม่ แล้วเรียกใช้ตัวที่มีอยู่แล้วแทน

### `.gitignore` (root ของ repo)
```
data/*
!data/dataset3/
data/dataset3/*
!data/dataset3/splits.json      ← exception: splits.json track ผ่าน git (เล็ก + จำเป็นต่อ reproduce)
models/
outputs/
test_set/
*.pth
*.jpg / *.jpeg / *.png
*.zip
__pycache__/
```

### วิธีอัปโหลดรูปภาพขนาดใหญ่ขึ้น Marimo (2026-10-11)

RAILAB file manager มี size limit — ถ้า zip ใหญ่กว่า ~100MB ให้ใช้ Google Drive + gdown:
```python
# 1. สร้าง zip บน local (PowerShell)
# Compress-Archive -Path "data\dataset4\*.jpg" -DestinationPath "Desktop\dataset4_images.zip"
# 2. Upload ขึ้น Google Drive แล้ว get shareable link (Anyone with the link)
# 3. Download บน Marimo
FILE_ID = "1ABC..."  # เอา ID จาก drive.google.com/file/d/<ID>/view
run(f"pip install gdown -q --break-system-packages && "
    f"mkdir -p /workspace/AggNet/data/dataset4 && "
    f"gdown {FILE_ID} -O /workspace/AggNet/data/dataset4_images.zip")
# 4. Unzip ด้วย Python (ไม่มี unzip binary)
run("""python3 -c "
import zipfile, os
with zipfile.ZipFile('/workspace/AggNet/data/dataset4_images.zip') as z:
    z.extractall('/workspace/AggNet/data/dataset4/')
print('Done:', len([f for f in os.listdir('/workspace/AggNet/data/dataset4') if f.endswith('.jpg')]), 'jpg')
" """)
```

### สิ่งที่ต้องเช็คทุกครั้งที่ย้าย/อัปโหลด dataset ใหม่บน Marimo
- ระวัง **nested folder ซ้ำ** ถ้า unzip ด้วย `unzip -o X.zip -d X` ทั้งที่ zip มีโฟลเดอร์ชื่อเดียวกันอยู่ข้างในอยู่แล้ว จะได้ `X/X/...` ซ้อนกัน 2 ชั้น — เช็คด้วย `find /workspace -maxdepth 3 -iname 'AggNet' -type d` ก่อนเสมอ
- ถ้า dataset โต/เปลี่ยนขนาด (จำนวน samples เปลี่ยน) **ต้องรัน `code/make_splits.py` ใหม่เสมอ** — `splits.json` เก่าจะไม่ครอบคลุม sample_id ใหม่ และ `train()` จะ error/skip ถ้าไม่มี `splits.json` เลย

### รัน background process (train / web app) ห้ามใช้ `capture_output=True`
`subprocess.run(["bash","-lc", cmd], capture_output=True)` ร่วมกับคำสั่งที่ backgrounded ด้วย `&` **จะค้างตลอดกาล** — pipe ที่ capture stdout/stderr ไม่ปิดจนกว่าทุก process (รวม backgrounded child) จะปิด fd หมด เป็น gotcha ของ Python subprocess เอง ไม่เกี่ยวกับ Marimo ใช้ฟังก์ชันแยกแทน:
```python
def launch_bg(cmd):
    subprocess.run(["bash", "-lc", cmd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL)

launch_bg("cd /workspace/AggNet && nohup python3 code/aggnet_dataset4.py > outputs/dataset4/train.log 2>&1 < /dev/null &")
```
ถ้า cell ค้างไปแล้ว (เผลอใช้ `run()`/`capture_output=True`) กด **Stop/Interrupt cell** ได้เลย — process ที่ `nohup` ไปแล้วไม่ตายตาม (detach จาก cell/kernel แล้ว รอด reconnect/restart kernel ได้ด้วย) เช็คสถานะจริงด้วย `ps aux | grep python3`

⚠️ **Web app ต้องใช้ `os.system` ไม่ใช่ `launch_bg`** (2026-10-12) — `launch_bg` ใช้ `subprocess.run()` ซึ่ง block เมื่อ redirect output ไปไฟล์ (`> app.log`) เพราะ pipe ไม่ปิด ให้ใช้:
```python
import os
# Kill old process ก่อน (fuser ไม่มีบน container นี้)
subprocess.run(["pkill", "-f", "app_aggnet_qc"], capture_output=True)
# Launch ด้วย os.system (return ทันที)
os.system("nohup python3 /workspace/AggNet/code/app_aggnet_qc.py "
          "> /workspace/AggNet/outputs/dataset4/app.log 2>&1 &")
# เช็ค log
run("tail -20 /workspace/AggNet/outputs/dataset4/app.log")
```

### เข้าถึง Web App จากภายนอก (RAILAB ไม่มี port forwarding ในตัว)

**ปัจจุบัน (2026-10-22): ใช้ Cloudflare Named Tunnel — URL ถาวร `app.aggnet-qc.com`**

```python
# ดาวน์โหลด cloudflared (ถ้า container ใหม่)
run("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
    "-O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")

# Start named tunnel ด้วย token จาก Cloudflare dashboard
launch_bg(f"cloudflared tunnel run --token {TOKEN} &")
```

**TOKEN:** เก็บใน Marimo cell ชื่อ `TOKEN` — ถ้า Error 1033 ให้กด **Rotate token** ใน Cloudflare dashboard (`Zero Trust → Networks → Tunnels → aggnet-qc → Edit → Rotate token`) แล้วอัพเดต cell TOKEN ใหม่

⚠️ **RAILAB reset session ทุกครั้ง:** pip packages หายหมด — ต้อง install + start tunnel + start Flask ใหม่เสมอ

⚠️ **Supabase free tier:** project หยุดอัตโนมัติถ้าไม่มีกิจกรรมนาน — ถ้า `DB: disabled (ENOTFOUND tenant not found)` ให้ไปกด **"Resume project"** ใน [supabase.com](https://supabase.com) ก่อน แล้วรอ 1-2 นาที

**Startup sequence หลัง session reset (รันใน cell-45 ที่มี `os`):**
```python
# 0. Install packages (ทุก session reset)
os.system("pip install psycopg2-binary reportlab Pillow --break-system-packages -q")
# 1. Start Flask
os.system("pkill -f app_aggnet_qc; sleep 2")
os.system("nohup python3 /workspace/AggNet/code/app_aggnet_qc.py > /workspace/AggNet/outputs/dataset4/app.log 2>&1 &")
# 2. Start Cloudflare tunnel
os.system("pkill -f cloudflared; sleep 1")
os.system(f"nohup cloudflared tunnel run --token {TOKEN} > /workspace/AggNet/cf.log 2>&1 &")
# 3. ตรวจสอบ
run("sleep 5 && grep 'DB:' /workspace/AggNet/outputs/dataset4/app.log | tail -3")
```

**Login credentials (ปัจจุบัน):**
- Username: `PROS Concrete` (company_id=1) — account หลักที่มีข้อมูลทั้งหมด
- Password: `pros1234` (reset 2026-11-07, pbkdf2:sha256)

**เดิม (ชั่วคราว):** trycloudflare.com URL (ไม่ใช้แล้ว)

### Web App (`app_aggnet_qc.py`) — สถานะปัจจุบัน (2026-10-24)

**URL:** `https://app.aggnet-qc.com`
**Port:** 5000 (Flask dev server)
**Auth:** Multi-company login — `session['company_id']`, `session['company_name']`
**DB:** Supabase PostgreSQL Transaction Pooler `aws-0-ap-southeast-2.pooler.supabase.com:6543` (IPv4)

**ฟีเจอร์ปัจจุบัน:**
- วิเคราะห์ภาพหิน → Sieve Table + Gradation Chart + FM
- ดาวน์โหลด PDF Report (Thai font Sarabun, เลขที่เอกสารมุมบนขวา, ภาพตัวอย่างหิน)
  - หิน 3/4": ภาพขึ้นหน้าใหม่ (`PageBreak`); หิน 3/8": ต่อท้ายหน้าเดิม
- หน้าประวัติ `/history`: ดูผล, PDF, แก้ไข/วิเคราะห์ใหม่ (มี date/time), ลบ, Export CSV
- ระบบเลขที่เอกสาร `doc_no` format `{YEAR}-{SEQ:04d}` (เช่น `2026-0001`) — ใช้ MAX ไม่ซ้ำ
- เวลา 12h AM/PM, Timezone Asia/Bangkok (UTC+7)
- Sort หัวตาราง History (client-side JS, toggle asc/desc)
- Filter ประวัติตามวันที่ (`COALESCE(tested_date, analyzed_at::date)`)
- Export CSV: มี DocNo, ใช้ tested_date/tested_time
- รูปภาพบันทึกลงดิสก์: `uploads/{company_id}/{doc_no}.jpg`
- **📊 Lab Label**: ปุ่มท้ายแต่ละแถว → modal กรอก %ผ่านจริงจาก lab → บันทึก `label_json` ใน DB
  - pre-fill ค่าเดิมเมื่อเปิด modal ซ้ำ (GET /history/<id>/label)
  - คอลัมน์ "สถานะ" แสดง ✅ บันทึกผล Lab แล้ว / ⬜ ยังไม่บันทึกผล Lab
  - Pagination 10/25/50/100 แถวต่อหน้า (localStorage)
- **FM Formula**: 3/4" ไม่รวม Pan; 3/8" รวม Pan (แทน #16)
- **📋 ผลวิเคราะห์**: ปุ่มท้ายแต่ละแถว (active เฉพาะ has_label=true) → PDF Comparison Report (1 หน้า A4)
  - ตารางเปรียบเทียบ: 6 ตะแกรง (3/4"–Pan) | AI % | Lab % | Diff% | สถานะ — ไฮไลท์แดงถ้า Diff>5%
  - MAE Summary (compact): `MAE = X.XX% → ดีมาก/พอใช้/ควรปรับปรุง | ตะแกรงผ่าน X/6`
  - Dual-line Gradation Chart: AI (น้ำเงิน) vs Lab จริง (เขียว) บน ASTM range
  - รองรับทั้ง 3/4" (6 จุด) และ 3/8" (5 จุด ตัด 3/4" ออก) — lookup by sieve name ไม่ใช่ index

**DB Schema — ตาราง analyses:**
```sql
id, company_id, analyzed_at (TIMESTAMPTZ), agg_type, source, fm,
sieve_json (JSONB), zones_json (JSONB), image_filename,
doc_no VARCHAR(50), tested_date DATE, tested_time VARCHAR(20),
label_json JSONB
```

**Routes:**
```
GET      /history                    — หน้าประวัติ
GET      /history/<id>/detail        — JSON ผลวิเคราะห์
GET      /history/<id>/pdf           — ดาวน์โหลด PDF
POST     /history/<id>/reanalyze     — วิเคราะห์ใหม่ด้วยภาพใหม่
POST     /history/<id>/delete        — ลบ record
GET/POST /history/<id>/label         — GET: ดึง label_json | POST: บันทึก lab label
GET      /history/<id>/compare_pdf   — PDF Comparison Report (AI vs Lab)
GET      /export                     — Export CSV
```

**Chart & PDF functions สำคัญ:**
- `generate_chart(pred_6, source_name, agg_type)` — Single-line gradation chart
- `generate_compare_chart(ai_vals, lab_vals, agg_type, sieve_names)` — Dual-line chart AI vs Lab
  - รับ list ความยาว = len(sieve_names); build lookup dict แล้ว filter ตาม plot_sieves
  - 3/4": plot_sieves=['3/4"','1/2"','3/8"','#4','#8','Pan'] (6 จุด)
  - 3/8": plot_sieves=['1/2"','3/8"','#4','#8','Pan'] (5 จุด)
- `generate_compare_pdf(row, sieve_json, label_json)` — PDF 1 หน้า A4
  - COMPARE_SIEVES=['3/4"','1/2"','3/8"','#4','#8','Pan'] — lookup by name ทั้ง AI และ Lab
  - None ถ้าไม่มีใน sieve_json (เช่น 3/4" สำหรับ 3/8" stone) → แสดง '-' ในตาราง
- `generate_pdf(pred_6, source, agg_type, ...)` — PDF Report หลัก
- `compute_sieve_table(pred_6)` — (passing[7], ind_retain[7], cu_retain[7])
- `compute_fm(cu_ret_full, agg_type)` — FM formula
- `to_12h(time_str)`, `generate_doc_no(company_id)`, `save_image_file()`, `get_image_path()`
- `get_conn()` — SET TIME ZONE 'Asia/Bangkok' ทุก connection
- `save_label(analysis_id, company_id, label_data)` — บันทึก label_json ลง DB

**JS functions สำคัญ (history page):**
- `openComparePdf(id)` — เปิด /history/<id>/compare_pdf ใน tab ใหม่
- `openLabel(id, docNo)` — async fetch pre-fill + เปิด modal
- `saveLabel()` — POST label_json, update badge in-place
- `initPagination()`, `setPageSize(n)`, `renderPage()` — client-side pagination

**Workflow Retrain โมเดลจาก Lab Label:**
```bash
python code/export_labels_from_db.py   # export label+ภาพจาก DB → labels.csv
python code/make_splits.py             # สร้าง splits.json ใหม่
python code/aggnet_dataset4.py         # fine-tune โมเดล
# restart Flask → โมเดลใหม่ใช้งานได้ทันที
```

### Package ที่ต้องติดตั้งเพิ่มบน environment ใหม่ (ไม่มีติดมากับ image)
```
pip install flask reportlab
apt-get update && apt-get install -y p7zip-full   # ถ้าต้องแตกไฟล์ .7z
```
(torch/torchvision/pandas/numpy/matplotlib มีอยู่แล้ว — เช็คด้วย `pip list` หรือ error ตอน import ก่อนเสมอถ้าเจอ `ModuleNotFoundError` บน environment ใหม่)

### ⚠️ ข้อมูลดิบใน `data/` ไม่มี safety net — อย่าลบทิ้งจนกว่าจะ sync สำเร็จแน่นอน
`data/dataset3/` (รูปภาพ + `labels.csv`) **ไม่ track ผ่าน git** (ยกเว้น `splits.json`) — ถ้าโฟลเดอร์นี้หายบน Marimo ไม่ว่าด้วยเหตุผลใด **`git pull` กู้คืนไม่ได้เลย** (2026-08-15 เคยเจอเหตุการณ์นี้จริง — ต้องอัปโหลด zip/7z ใหม่ทั้งหมด) เก็บไฟล์ zip/7z ต้นฉบับไว้ใน Marimo **My Files** เสมอเป็น backup ขั้นต่ำ ก่อนลบโฟลเดอร์เก่าทิ้งต้องมั่นใจว่าของใหม่ sync เข้าที่แล้วจริง (เช็คจำนวนไฟล์/แถวให้ตรงก่อน)

---

## สิ่งที่ยังไม่ได้ทำ / TODO

### Priority สูง (ทำก่อน)
- [ ] **เพิ่มข้อมูล Aggregate 1 inch** ให้ถึง ≥ 7 samples เพื่อเปิด train Model C (ยังมีแค่ 1 sample)
- [ ] Deploy web app ขึ้น production จริง (Fly.io/Cloud Run + Basic Auth)
- [ ] Confirm label ซ้ำใหม่ 4 sample (240,259,344,345) กับทีมเก็บข้อมูล
- [ ] หาไฟล์ภาพ `Sample_330`, `Sample_354`, `Sample_421` ที่หายใน dataset4 หรือลบ row ออก
- [ ] ขอ ASTM C33 size class + Control range ของ Model B (No4/No8) เพื่อทำ Production Ratio analysis ให้ครบ
- [ ] ปรับปรุง Model A (3/4") — Sample Acc ยังต่ำ ~42% เพราะข้อมูลหลาย source; ลอง source-stratified augmentation หรือเพิ่ม data
- [x] ~~Run 11 (dataset4, 469 samples, A100)~~ — เสร็จ 2026-10-12, Model A MAE 5.22%, Model B MAE 3.07%
- [x] ~~อัปเดต web app ให้โหลด dataset4 models~~ — `app_aggnet_qc.py` ชี้ไป `models/dataset4/` แล้ว (2026-10-12)
- [x] ~~อัปเดต Web App~~ — ใช้ CBAM+MT model, Report 3/8" ตัด 1"/3/4" แล้ว; ลบสูตร FM จาก PDF; Thai font (Sarabun); default time = ปัจจุบัน
- [x] ~~History page ครบ~~ — ดูผล modal, PDF, re-analyze, delete, Export CSV (2026-10-22)
- [x] ~~ระบบเลขที่เอกสาร (doc_no)~~ — `2026-0001` format, แสดงใน PDF + history + modal (2026-10-22)
- [x] ~~Timezone fix (UTC→UTC+7)~~ — `SET TIME ZONE 'Asia/Bangkok'` ใน get_conn() (2026-10-22)
- [x] ~~Sort ที่หัวตาราง history~~ — client-side JS, toggle asc/desc (2026-10-22)
- [x] ~~บันทึก tested_date/tested_time ลง DB~~ — filter ใช้ COALESCE(tested_date, analyzed_at::date) (2026-10-22)
- [x] ~~Cloudflare Named Tunnel (URL ถาวร)~~ — `app.aggnet-qc.com` (2026-10-22)
- [x] ~~CSV Export: DocNo + date/time ถูกต้อง~~ (2026-10-23)
- [x] ~~รูปภาพใน PDF~~ — uploads/{company_id}/{doc_no}.jpg, PageBreak 3/4" (2026-10-23)
- [x] ~~Lab Label button~~ — modal %ผ่าน+น้ำหนัก, label_json, export_labels_from_db.py (2026-10-23)
- [x] ~~FM formula fix (3/4" ไม่รวม Pan)~~ (2026-10-23)
- [x] ~~PDF Comparison Report (AI vs Lab)~~ — dual-line chart, ตารางเปรียบเทียบ, MAE compact, fit 1 A4 page (2026-10-24)
- [x] ~~ปุ่ม "📋 ผลวิเคราะห์" ใน history table~~ — active เฉพาะ has_label, lookup by sieve name รองรับทั้ง 3/4" และ 3/8" (2026-10-24)
- [x] ~~รัน training ครั้งแรกบน RAILAB Marimo~~ — Run 09 เสร็จแล้ว
- [x] ~~k-fold cross-validation~~ — implement แล้ว 2026-08-15 (`train_kfold()`)
- [x] ~~เพิ่มข้อมูล 339 → 469 samples (dataset4)~~ — dataset4 พร้อมแล้ว, Run 11 กำลังรัน

### Priority กลาง
- [ ] เพิ่ม `scaler.json` บันทึก weight normalization params (ปัจจุบัน hardcode WEIGHT_MIN/MAX)
- [ ] ASTM C33 gradation limits shading ใน grading curve plot
- [ ] Export batch inference เป็น CSV
- [ ] Tune multi-task loss weights (w_grad, w_prod) — ปัจจุบัน 0.3/0.3

### Priority ต่ำ
- [ ] เพิ่ม Isotonic Regression post-processing เพื่อบังคับ monotonic ตอน inference
- [ ] เพิ่ม Auto-detect agg_type จากภาพ (ตอนนี้ user ต้องเลือกเอง)
- [ ] Attention map visualization เพื่อดูว่า CBAM โฟกัสตรงไหน

### สำเร็จแล้ว ✅
- [x] Source-aware split (70/20/10 train/val/test, splits.json)
- [x] CBAM Attention Module
- [x] Multi-Task Learning (gradation class + production ratio)
- [x] Test set evaluation (held out)
- [x] Production Ratio Analysis

---

## หมายเหตุสำหรับ Claude

เมื่อ user ขอทำ task ใดในโปรเจคนี้:
1. **อ่าน experiment_log.md** ก่อนเสมอ เพื่อเข้าใจว่าทดลองอะไรไปแล้วบ้าง
2. **เสนอ code ที่ run ได้ทันที** — ไม่ใช่ pseudocode เท่านั้น
3. **แจ้ง assumption** เช่น สมมติว่า labels.csv มี column ชื่อ `weight_g`
4. **Dataset ปัจจุบัน 339 samples** (3_4inch: 236, 3_8inch: 102, 1inch: 1) — ทุก suggestion ต้องคำนึงถึง overfitting (เดิม 145 samples ก่อน 2026-07-19, 235 ก่อน 2026-08-15)
5. **ตรวจสอบ monotonic constraint** ทุกครั้งที่มี prediction output
6. **อ้างอิง config ใน aggnet_dataset3.py** ก่อนแนะนำ hyperparameter
7. **Model ปัจจุบันใช้ CBAM + Multi-Task** — อย่าแนะนำ architecture ที่ถอยหลังกลับไป GAP ธรรมดา
8. **splits.json** กำหนด test + 5-fold pool (ตั้งแต่ 2026-08-15) — อย่าใช้ random split ใหม่เอง, train ผ่าน `train_kfold()` ไม่ใช่ `train()` เดิม (ถูกลบไปแล้ว)
9. **Path ปัจจุบันคือ `/workspace/AggNet` ไม่ใช่ `/root/AggNet`** (เปลี่ยนแพลตฟอร์มเป็น RAILAB Marimo ตั้งแต่ 2026-07-19) — sync โค้ดผ่าน git (ดู [Environment & Workflow](#environment--workflow-2026-07-19)) ไม่ใช่ SSH แล้ว
