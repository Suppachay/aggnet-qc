# Experiment Log — Aggregate QC AI (AggNet)

> บันทึกผลการทดลองเทรนทุกครั้ง เพื่อ track การพัฒนาและป้องกันการทดสอบซ้ำ
> อัปเดตไฟล์นี้ทุกครั้งหลัง train เสร็จ

---

## วิธีบันทึก

คัดลอก template ด้านล่างมาต่อท้าย แล้วกรอกข้อมูล:

```
### Run [หมายเลข] — [วันที่]
...
```

---

## Template

```markdown
### Run XX — YYYY-MM-DD

**Script:** /root/AggNet/code/aggnet_dataset3.py (หรือชื่อไฟล์)
**Dataset:** /root/AggNet/data/dataset3 (N samples)

**Config ที่เปลี่ยน (จาก default):**
- PARAM = ค่า  ← เหตุผลที่เปลี่ยน

**Results:**
| Metric | ค่า |
|--------|-----|
| Best Val Loss | |
| MAE (avg) | % |
| Per-sieve Acc (±5%) | % |
| Sample Acc (±5%) | % |
| R² (3/4"–3/8") | |
| Stopped at Epoch | / MAX_EPOCHS |

**สังเกต:**
- 

**ขั้นตอนถัดไป:**
- 
```

---

## Runs

### Run 01 — 2025-XX-XX (ก่อนมี log — สรุปจากโค้ดปัจจุบัน)

**Script:** /root/AggNet/code/aggnet_dataset3.py  
**Dataset:** /root/AggNet/data/dataset3 (18 samples, val_split=0.2 → train 14 / val 4)

**Config หลัก (ณ วันที่สร้าง log):**
- BATCH_SIZE = 2
- LR = 0.0003
- MAX_EPOCHS = 500
- PATIENCE = 60
- WEIGHT_DECAY = 1e-3
- LR Scheduler: CosineAnnealingWarmRestarts (T0=50, Tmult=2) + ReduceLROnPlateau
- Loss: MonotonicMSELoss (mono_weight=0.5)
- Architecture: AggNet custom (Stem→msEnc×2→GAP→Fusion MLP), ~trainable params ขนาดเล็ก
- Augmentation: MaxAug (HFlip, VFlip, Rotation20, ResizedCrop, ColorJitter, Grayscale, GaussBlur, RandomErasing)

**Results:** ยังไม่มีข้อมูล — กรอกหลัง run ครั้งแรกด้วย config นี้

**หมายเหตุ:**
- Config นี้คือ current state ของ aggnet_dataset3.py
- ก่อนหน้านี้มีการปรับ val_split จาก 0.33 → 0.2 เพื่อให้ train set ใหญ่ขึ้น (14 vs 12 samples)
- เพิ่ม PATIENCE จากค่าเดิมเป็น 60 เพราะ dataset เล็ก loss อาจ fluctuate
- เพิ่ม WEIGHT_DECAY เป็น 1e-3 เพื่อ regularization แรงขึ้น

---

---

## การเตรียม Dataset & โค้ด (2026-06-04) — ก่อน train จริง

### สิ่งที่ทำในเซสชันนี้

#### 1. สร้าง skill.md และ experiment_log.md
- สร้าง `/root/AggNet/skill.md` — documentation สัมพันธ์กับโค้ดจริง (architecture, config, dataset format)
- สร้าง `/root/AggNet/experiment_log.md` — ไฟล์นี้ สำหรับ track การทดลอง

#### 2. อัปเดต labels.csv: 18 → 55 samples
- ไฟล์เดิมมีเพียง 18 samples และ **sample 13–14 มี label ซ้ำกัน** (ข้อมูลผิด)
- อัปเดตเป็น 55 samples ครบถ้วน แก้ไข sample 14 ให้ถูกต้อง (`91.34, 57.77, 35.32`)
- ลบ BOM character (`\xef\xbb\xbf`) ออกจากหัวไฟล์ที่ติดมาจาก Excel
- Dataset ประกอบด้วย 2 ประเภท: **Aggregate 3_4inch** (47 samples) และ **Aggregate 3_8inch** (8 samples)
- ยืนยันภาพ 55 ใบครบ (`Sample_001.jpg` – `Sample_055.jpg`)

#### 3. อัปเดต aggnet_dataset3.py
| จุดที่เปลี่ยน | เดิม | ใหม่ | เหตุผล |
|---|---|---|---|
| `BATCH_SIZE` | 2 | 8 | dataset ใหญ่ขึ้น 3x |
| Model input (scalar) | weight(1-dim) | weight + agg_type(2-dim) | 3_4inch vs 3_8inch มี pattern ต่างกันสิ้นเชิง |
| `AggNet` fusion input | `Linear(65→32)` | `Linear(66→32)` | รองรับ input 2-dim |
| `AGG_TYPE_MAP` | ไม่มี | `{3_4inch: 0.0, 3_8inch: 1.0}` | encode ประเภทหิน |
| `predict()` | ไม่มี `agg_type` | มี `agg_type` param | inference ต้องระบุประเภทหิน |

#### 4. สถานะปัจจุบัน
- ✅ Dataset พร้อม: 55 samples, labels ถูกต้อง, ภาพครบ
- ✅ โค้ดพร้อม train: `/root/AggNet/code/aggnet_dataset3.py`
- ⏳ ยังไม่ได้ train — รอรัน `python /root/AggNet/code/aggnet_dataset3.py`

#### 5. สิ่งที่ต้องระวังตอน train
- Aggregate 3_8inch มีเพียง 8 samples → val set อาจไม่มี 3_8inch เลยถ้า split ไม่ดี
- ควร stratify split ตาม `Aggregate Type` ในอนาคต

---

### Run 02 — 2026-06-04 (Train ครั้งแรกกับ 55 samples — ผลแย่)

**Script:** /root/AggNet/code/aggnet_dataset3.py  
**Dataset:** /root/AggNet/data/dataset3 (55 samples, val_split=0.2 → train 44 / val 11)

**Config:**
- BATCH_SIZE = 8, LR = 0.0003, MAX_EPOCHS = 500, PATIENCE = 60
- SIEVE_COLS ยังมี 1inch อยู่ (bug — ยังไม่ได้ตัดออกจริง)
- Split: random ไม่ stratify ตาม agg_type

**Results:**
| Metric | ค่า |
|--------|-----|
| MAE (avg) | 9.18% |
| Per-sieve Acc (±5%) | 45.5% |
| Sample Acc (±5%) | 0.0% |
| R² (3/4"–3/8") | -1.0000 |

**วิเคราะห์ปัญหา:**
- R² = -1.0 → model แย่กว่าการ predict ค่าเฉลี่ย → model ไม่ได้เรียนรู้จริง
- สาเหตุหลัก: **1inch ยังอยู่ใน SIEVE_COLS** — 3_4inch sample มี 1inch=100, 3_8inch sample มี 1inch=0 → bimodal distribution ทำให้ gradient สับสน
- สาเหตุรอง: **split ไม่ stratify** → val set อาจมีสัดส่วน 3_8inch ผิดปกติ
- MAE ต่ำใน #4, #8, Pan เพราะค่าใกล้ 0 เกือบทุก sample (ง่ายต่อการ predict)

**แก้ไขก่อน train ครั้งถัดไป (ทำแล้ว 2026-06-04):**
- ✅ ตัด 1inch ออกจาก SIEVE_COLS จริงๆ → เหลือ 6 sieves (3/4", 1/2", 3/8", #4, #8, Pan)
- ✅ เปลี่ยน split เป็น stratified ตาม agg_type (3_4inch / 3_8inch)
- ✅ เพิ่ม model capacity: stem 16→32, enc 32/64→64/128, fusion 66→130→64→6

---

---

### Run 03 — 2026-06-04 (Train แยก agg_type — ผลดีขึ้นแต่ยังไม่พอ)

**Script:** /root/AggNet/code/aggnet_dataset3.py (หลังแก้ stratified split + ตัด 1inch)  
**Dataset:** /root/AggNet/data/dataset3 (55 samples, stratified val → 3_4inch: train 38/val 10, 3_8inch: train 6/val 1)

**Config ที่เปลี่ยนจาก Run 02:**
- ตัด `1inch` ออกจาก SIEVE_COLS จริงๆ → 6 sieves
- Stratified split ตาม agg_type
- Model capacity เพิ่ม: stem 16→32, enc 32/64→64/128

**Results:**
| Metric | ค่า |
|--------|-----|
| MAE (avg) | 8.60% |
| Per-sieve Acc (±5%) | 53.3% |
| Sample Acc (±5%) | 0.0% |
| R² (3/4"–3/8") | 0.4615 |

**Per-sieve:**
- 3/4": MAE 15.77%, R²=0.495, Acc 10%
- 1/2": MAE 10.31%, R²=0.395, Acc 50%
- 3/8": MAE 14.32%, R²=0.494, Acc 10%
- #4: MAE 5.40%, R²=-1.0, Acc 70%
- #8: MAE 3.21%, R²=-1.0, Acc 90%

**วิเคราะห์:**
- R² ดีขึ้นจาก -1.0 → 0.46 แต่ MAE 3/4" และ 3/8" ยังสูงมาก (~15%)
- ต้นเหตุ: mix 3_4inch (3/4"=73-99%) กับ 3_8inch (3/4"=0%) ใน model เดียวกัน แม้มี agg_type flag ก็ยังสับสน
- Data analysis: 3_8inch มี 3 sieve แรกเป็นค่าคงที่ทุก sample → ไม่ควร predict ด้วย CNN

**แก้ไขก่อน Run 04 (ทำแล้ว 2026-06-04):**
- ✅ แยก train เป็น 2 model อิสระ: `aggnet_34_best.pth` (6 sieves) และ `aggnet_38_best.pth` (3 sieves: No4/No8/Pan)
- ✅ 3_8inch model predict เฉพาะ No4/No8/Pan (3/4"=0, 1/2"=100, 3/8"≈99.7 hardcode ค่าคงที่)
- ✅ plot functions รับ sieve_labels dynamic
- ✅ load_records รับ sieve_cols parameter

---

---

### Run 04 — 2026-06-04 (แยก 2 model — Model B: 3_8inch เสร็จแล้ว)

**Script:** /root/AggNet/code/aggnet_dataset3.py (dual-model mode)  
**Dataset:** /root/AggNet/data/dataset3 (55 samples)

#### Model B: Aggregate 3_8inch (`aggnet_38_best.pth`)
**Dataset split:** train 6 / val 1 (stratified — val set มีเพียง 1 sample)  
**Predict:** No4, No8, Pan (3 sieves) — 3/4"=0, 1/2"=100, 3/8"≈99.7 hardcode  
**Stopped at:** Epoch 500/500 (ไม่ trigger early stopping)  
**Best Val Loss:** 0.00065

**Results:**
| Metric | ค่า |
|--------|-----|
| MAE (avg) | **2.49%** |
| Per-sieve Acc (±5%) | **100.0%** |
| Sample Acc (±5%) | **100.0%** |
| R² | N/A (variance ต่ำเกินไป) |

**Per-sieve:**
- No4: MAE 2.50%, Acc 100%
- No8: MAE 1.86%, Acc 100%
- Pan: MAE 3.11%, Acc 100%

**⚠️ ข้อควรระวัง:**
- Val set มีเพียง **1 sample** → metrics 100% ไม่ได้หมายความว่า generalize ได้จริง
- ต้องรอข้อมูลเพิ่มเพื่อยืนยัน (ปัจจุบัน 3_8inch มีเพียง 7 samples)
- ผล val loss ลดลงต่อเนื่องจนถึง epoch 500 → อาจ train ได้นานกว่านี้ถ้าต้องการ

#### Model A: Aggregate 3_4inch (`aggnet_34_best.pth`)
**Dataset split:** train 39 / val 9 (stratified)  
**Predict:** 3_4inch, 1_2inch, 3_8inch, No4, No8, Pan (6 sieves)  
**Stopped at:** ~epoch 230 (early stopping, PATIENCE=60)  

**Results:**
| Metric | ค่า |
|--------|-----|
| MAE (avg) | **3.84%** |
| Per-sieve Acc (±5%) | **83.3%** |
| Sample Acc (±5%) | **44.4%** |
| R² (3/4"–3/8") | 0.0051 |

**Per-sieve:**
| Sieve | MAE | R² | Acc (±5%) |
|---|---|---|---|
| 3/4" | 3.11% | 0.097 | 88.9% |
| 1/2" | 7.84% | -0.044 | 55.6% |
| 3/8" | 6.16% | -0.037 | 55.6% |
| No4 | 2.06% | N/A | 100% |
| No8 | 2.00% | N/A | 100% |
| Pan | 1.90% | N/A | 100% |

**วิเคราะห์:**
- No4/No8/Pan ดีมาก (MAE < 2.1%, Acc 100%) เพราะค่าต่ำและ variance น้อย
- **1/2" และ 3/8" ยังแย่** (MAE 7-8%, R²<0) — เป็น sieve ที่มี variance สูงสุด (std ~15-14%)
- R² ≈ 0 หมายความว่า model เกือบจะ predict ค่าเฉลี่ยเท่านั้น ยังไม่ได้เรียนรู้ pattern จากภาพจริงๆ
- Training curve: val loss < train loss ตลอด → ไม่ overfit แต่ underfitting บน 1/2" และ 3/8"

**สาเหตุที่เป็นไปได้:**
1. Dataset 48 samples ยังน้อยเกินไปสำหรับ 1/2" ที่ std=15.8%
2. Model อาจต้องการ visual feature ที่ละเอียดกว่านี้เพื่อแยก 1/2" ออก
3. Val set 9 samples อาจยัง noisy สำหรับ R²

**ขั้นตอนถัดไปที่แนะนำ:**
- [ ] เพิ่มข้อมูลให้มากขึ้น โดยเฉพาะ sample ที่ 1/2" vary มาก (12–69%)
- [ ] ลอง pretrained backbone (EfficientNet-B0) เมื่อมีข้อมูล > 80 samples
- [ ] ลอง TTA (Test-Time Augmentation) ตอน inference เพื่อลด variance

---

---

## สรุปภาพรวมทั้งหมด (2026-06-04)

### Timeline การพัฒนา

#### ช่วงที่ 1: เตรียม Infrastructure
- สร้าง `skill.md` และ `experiment_log.md` เพื่อ track การทำงาน
- อัปเดต `labels.csv` จาก 18 → 55 samples (แก้ข้อมูลซ้ำ sample 14, ลบ BOM)
- ยืนยันภาพครบ 55 ใบ (`Sample_001.jpg` – `Sample_055.jpg`)

#### ช่วงที่ 2: ปรับโค้ด aggnet_dataset3.py
| การเปลี่ยนแปลง | เหตุผล |
|---|---|
| เพิ่ม `agg_type` (0/1) เป็น model input | 3_4inch vs 3_8inch มี pattern ต่างกันสิ้นเชิง |
| BATCH_SIZE 2 → 8 | dataset ใหญ่ขึ้น 3x |
| ตัด `1inch` ออกจาก SIEVE_COLS | 3_4inch=100% แต่ 3_8inch=0% → bimodal ทำให้ model สับสน |
| เปลี่ยน split เป็น stratified ตาม agg_type | ให้ train/val มีทั้ง 2 ประเภท |
| เพิ่ม model capacity (stem 16→32, enc 32/64→64/128) | dataset ใหญ่ขึ้นรับ capacity ได้มากขึ้น |
| แยก train เป็น 2 model (Model A/B) | 3_8inch มี 3 sieve แรกเป็นค่าคงที่ ไม่ควร train รวม |

#### ช่วงที่ 3: Training Results

| Run | Model | MAE | Per-sieve Acc | Sample Acc | R² | หมายเหตุ |
|---|---|---|---|---|---|---|
| Run 02 | รวม (55s, 7 sieves) | 9.18% | 45.5% | 0% | -1.0 | 1inch ยังอยู่, ไม่ stratify |
| Run 03 | รวม (55s, 6 sieves) | 8.60% | 53.3% | 0% | 0.46 | ดีขึ้นแต่ 1/2" 3/8" ยังแย่ |
| Run 04A | 3_4inch (48s) | 3.84% | 83.3% | 44.4% | 0.005 | หยุด ~epoch 230 |
| Run 04B | 3_8inch (7s) | 2.49% | 100% | 100% | N/A | val=1 sample, ระวัง overfit |

**Best model ปัจจุบัน:**
- `/root/AggNet/models/dataset3/aggnet_34_best.pth` → MAE 3.84%, No4/No8/Pan ดีมาก, 1/2" และ 3/8" ยัง underfitting
- `/root/AggNet/models/dataset3/aggnet_38_best.pth` → MAE 2.49% (val เพียง 1 sample)

#### ช่วงที่ 4: Web App (app_aggnet_qc.py)
**ปัญหาที่พบและแก้ไข:**
| ปัญหา | การแก้ไข |
|---|---|
| MODEL_PATH ผิด | แก้เป็น `/root/AggNet/models/dataset3/aggnet_34_best.pth` และ `aggnet_38_best.pth` |
| AggNet architecture ไม่ตรงกับ trained model | แก้ให้ตรงกับ stem→enc1→enc2→fusion MLP |
| ไม่มี weight/agg_type input | เพิ่ม predict รับ agg_type + weight |
| ไม่รองรับ 3_8inch | เพิ่ม MODEL_38, hardcode 3 sieve แรก |
| agg_type เป็น text input | เปลี่ยนเป็น dropdown |
| PDF เปิดไม่ได้ (Adobe Acrobat error) | ReportLab เรียก `md5(usedforsecurity=False)` ไม่รองรับบน OpenSSL นี้ → patch `pdfdoc.py` และ `utils.py` |

**สถานะ app:** รันอยู่ที่ port 5000, PDF สร้างได้ปกติ (105KB)

#### ช่วงที่ 5: ความรู้ที่ได้จาก Dataset Analysis
- **น้ำหนักมีผลต่อ prediction น้อยมาก** (เปลี่ยน 400→900g ผล %Passing เปลี่ยนไม่ถึง 1%) → สามารถ hardcode 650g หรือตัดออกในอนาคต
- **3_8inch**: 3/4"=0, 1/2"=100, 3/8"≈99.7 เป็นค่าคงที่ — ต้อง predict แค่ No4 และ No8
- **1/2" (std=15.8%) และ 3/8" (std=14.4%)** คือ sieve ที่ยากที่สุด เพราะ variance สูง

#### สิ่งที่ยังต้องทำต่อ
- [ ] เพิ่มข้อมูล 3_4inch ให้ถึง ~80–100 samples เพื่อลด underfitting บน 1/2" และ 3/8"
- [ ] ลอง EfficientNet-B0 backbone เมื่อมีข้อมูลมากพอ
- [ ] เพิ่ม Auto-detect agg_type จากภาพ (ตอนนี้ user ต้องเลือกเอง)
- [ ] ทดสอบ Web App กับภาพจริงหลายๆ ใบ

---

## Session 2 — 2026-06-12

### สิ่งที่ทำในเซสชันนี้

#### 1. อัปเดต Dataset: 55 → 82 samples (78 หลัง clean)
- เพิ่ม Sample_056–082 เข้า dataset3
- พบ **Aggregate Type ใหม่**: `Aggregate 1 inch` (Sample_057) — ยังไม่มีใน model เดิม
- ตรวจพบ **label ซ้ำ 4 คู่**: 040=027, 045=044, 047=028, 050=042
- เพิ่มฟังก์ชัน `clean_duplicates()` ใน `load_records()` → ตัดออกอัตโนมัติ → เหลือ **78 samples**

#### 2. เพิ่ม Model C (Aggregate 1 inch) ในโค้ด
- เพิ่ม `SIEVE_COLS_1INCH`, `AGG_TYPE_MAP['Aggregate 1 inch'] = 2.0`
- `train()` รองรับ filter `'Aggregate 1 inch'` → บันทึก `aggnet_1inch_best.pth`
- Guard: ถ้า sample < 4 → skip อัตโนมัติ (ปัจจุบันมีเพียง 1 sample)

#### 3. เปลี่ยน Architecture: Custom CNN → EfficientNet-B0 pretrained

**เหตุผล:** Custom CNN ไม่สามารถ extract visual feature ที่ discriminative ได้จาก 65 samples → predicted curve ออกมา pattern เดิมทุก sample (predict ค่าเฉลี่ย, R²≈0)

| การเปลี่ยนแปลง | รายละเอียด |
|---|---|
| Backbone | Custom CNN (scratch) → EfficientNet-B0 (pretrained ImageNet) |
| Feature dim | 128-dim → 1280-dim |
| Fusion head | 130→64→n → 1282→256→64→n |
| Training strategy | 1 phase → **2-phase** (freeze head / partial unfreeze) |
| Dropout | 0.5+0.4 → 0.3 (head only) |

---

### Run 05 — 2026-06-12 (EfficientNet-B0, Full Unfreeze Phase 2)

**Script:** aggnet_dataset3.py (EfficientNetAggNet, Phase1=30ep freeze, Phase2 full unfreeze)
**Dataset:** 78 samples (หลัง clean), 3_4inch: train 52 / val 13

**Config:**
- Phase 1: LR_HEAD=3e-4, FREEZE_EPOCHS=30 (head only)
- Phase 2: LR_FINETUNE=5e-5, CosineAnnealingWarmRestarts

**Results (Model A — 3_4inch):**
| Metric | ค่า |
|--------|-----|
| MAE (avg) | **6.16%** |
| Per-sieve Acc (±5%) | 61.1% |
| Sample Acc (±5%) | 8.3% |
| R² (3/4"~3/8") | -0.2626 |

**สังเกต:**
- Predicted curves **แตกต่างกันต่อ sample** แล้ว — EfficientNet IS reading images (ต่างจาก Custom CNN ที่ predict ค่าเฉลี่ยทุกรูป)
- Phase 2 (full unfreeze) ไม่เคยชนะ Phase 1 → best model คือ Phase 1 เสมอ → เปลี่ยน strategy

---

### Run 06 — 2026-06-12 (EfficientNet-B0, Partial Unfreeze Phase 2)

**Config เปลี่ยนจาก Run 05:**
- Phase 2: LR_FINETUNE=2e-5 (ลดลง), `CosineAnnealingLR` (ไม่ restart)
- Phase 2: `unfreeze_last_n_blocks(n=2)` แทน full unfreeze (1.1M params แทน 4M params)

**Results (Model A — 3_4inch):**
| Metric | ค่า |
|--------|-----|
| MAE (avg) | **6.16%** |
| Per-sieve Acc (±5%) | 61.1% |
| Sample Acc (±5%) | 8.3% |
| R² (3/4"~3/8") | -0.2626 |

**สังเกต:**
- ผลเหมือน Run 05 ทุกตัวเลข — Phase 2 ยังไม่เคยชนะ Phase 1
- Model B (3_8inch) oscillate หนักใน Phase 2 เพราะ train set มีเพียง ~10 samples
- **สรุป: ถึง ceiling ของ data แล้ว** — การ tune training strategy ไม่ช่วยอีกต่อไป

**Hard samples ที่ทำให้ MAE สูง (val set):**
| Sample | MAE | แหล่ง | ปัญหา |
|--------|-----|-------|-------|
| Sample 41 | 16.4% | สานนท์โรง 1 | 1/2"=69% (fine content สูงผิดปกติ) |
| Sample 49 | 9.8% | JOB 24mm | gradation ต่ำมาก (3/4"=95%, 1/2"=65%) |
| Sample 77 | 9.2% | สานนท์โรง 2 | pattern ต่างจาก majority |

**ขั้นตอนถัดไป:**
- [ ] **เพิ่มข้อมูล** — สิ่งเดียวที่จะช่วยได้ตอนนี้ เน้น "fine content สูง" (1/2">50%) และ "gradation ต่ำ" (3/4"<70%)
- [ ] ลอง source-aware split เพื่อลด val set bias
- [ ] อัปเดต Web App ให้ใช้ EfficientNetAggNet

---

## สรุปภาพรวม Session 2 (2026-06-12)

| Run | Architecture | MAE | Per-sieve Acc | Sample Acc | R² | หมายเหตุ |
|---|---|---|---|---|---|---|
| Run 04A | Custom CNN (old) | 3.84% | 83.3% | 44.4% | 0.005 | 48 samples, val 9 |
| Run 05/06 | EfficientNet-B0 | **6.16%** | 61.1% | 8.3% | -0.263 | 65 samples, val 13 — curve ดีขึ้น แต่ MAE สูงขึ้น |

**หมายเหตุ MAE สูงขึ้นทั้งที่ model ดีขึ้น:** val set ใหม่ (13 samples) มี hard samples เพิ่มขึ้น และ EfficientNet ไม่ได้ predict ค่าเฉลี่ย → error บน hard samples จึงสูงขึ้น แต่นี่คือ metric ที่ซื่อสัตย์กว่า

---

## Session 3 — 2026-06-25

### สิ่งที่ทำในเซสชันนี้

#### 1. อัปเดต Dataset: 82 → 147 samples (145 หลัง clean)
- เพิ่ม Sample_083–147 เข้า dataset3
- ตรวจพบ **label ซ้ำ 2 คู่**: 093=051, 132=049 → `clean_duplicates()` ตัดออกอัตโนมัติ
- **Near-duplicate**: Sample 041 ≈ 092 (ต่างกัน <0.02%, ภาพต่างกัน → เก็บไว้)
- ไม่พบ null values, missing images, หรือ monotonic violations
- Weight range: 500–699g (mean 652g)

| ประเภท | จำนวน (หลัง clean) |
|--------|-------------------|
| Aggregate 3_4inch | **104 samples** |
| Aggregate 3_8inch | **40 samples** |
| Aggregate 1 inch  | **1 sample** |
| **รวม** | **145 samples** |

#### 2. Production Ratio Analysis (Model A — % Individual Retain)

วิเคราะห์สัดส่วนการกระจายหินตาม ASTM เกณฑ์จากภาพตัวอย่างลูกค้า:
- Retain 3/4" = 1inch − 3_4inch
- Retain 1/2" = 3_4inch − 1_2inch
- Retain 3/8" = 1_2inch − 3_8inch

| Sieve | ASTM Range | Data Mean | % In ASTM | ปัญหา |
|-------|-----------|-----------|-----------|-------|
| Retain 3/4" | 25–45% | 12.0% | 6.7% | 93.3% ต่ำกว่า ASTM min |
| Retain 1/2" | 20–35% | 46.7% | 18.3% | 81.7% สูงกว่า ASTM max |
| Retain 3/8" | 20–55% | 20.2% | 55.8% | ดีที่สุดใน 3 sieve |

**0% ของ samples ผ่าน ASTM ครบทั้ง 3 sieve** — ตลาดจริงไม่มีหินที่ production ratio สมดุล

#### 3. Data Split: 70/20/10 (train/val/test) → splits.json

เปลี่ยนจาก random stratified split → **source-aware stratified split** บันทึกใน `splits.json`:

| Model | Train | Val | Test | รวม |
|-------|-------|-----|------|-----|
| A (3/4") | 73 | 21 | 10 | 104 |
| B (3/8") | 28 | 8 | 4 | 40 |

- Test set **held out** ไม่ใช้ตอน train เลย
- Source coverage: Train 24 / Val 17 / Test 10 sources
- Distribution สมดุล (mean %Passing ของ 3 splits ใกล้เคียงกัน)

#### 4. เพิ่ม CBAM Attention + Multi-Task Learning

**CBAM (Convolutional Block Attention Module):**
- Channel Attention (1280-ch → squeeze → expand) + Spatial Attention (7×7 conv)
- เพิ่ม parameter ~206K (5% ของ total)
- ช่วยให้ model โฟกัสบริเวณที่มี discriminative feature

**Multi-Task (Model A เท่านั้น):**
- Head B: Gradation class (coarse/medium/fine ตาม 1/2" %Passing)
- Head C: Production Ratio (% retain on 1/2" and 3/8")
- Loss: `L_passing + 0.3 × L_grad + 0.3 × L_prod`

#### 5. อัปเดต aggnet_dataset3.py
| จุดที่เปลี่ยน | เดิม | ใหม่ | เหตุผล |
|---|---|---|---|
| Data loading | `split_train_val()` random | `splits.json` fixed split | reproducible, test set held out |
| Dataset class | `AggDataset` (3 outputs) | `AggDatasetMT` (5 outputs) | multi-task targets |
| Backbone output | EfficientNet → GAP | EfficientNet → CBAM → Pool | attention-weighted features |
| Model heads | 1 head (passing) | 3 heads (passing + grad + prod) | multi-task learning |
| Loss | `MonotonicMSELoss` | `MultiTaskLoss` (Model A) | combined loss |
| Save path | `SAVE_DIR` | `MODEL_DIR` | แยก models กับ outputs |
| Evaluation | val only | val + test (held out) | honest evaluation |

---

### Run 07 — 2026-06-25 (Baseline EfficientNet-B0, 70/20/10 split)

**Script:** aggnet_dataset3.py (EfficientNet-B0 + GAP, ไม่มี CBAM/MT)
**Dataset:** 145 samples, splits.json

#### Model A — Aggregate 3_4inch (train 73 / val 21 / test 10)

**Stopped at:** Phase2 ep 60 (total 90), early stopping

**Validation Results:**
| Metric | ค่า |
|--------|-----|
| MAE (avg) | **7.72%** |
| Per-sieve Acc (±5%) | 55.6% |
| Sample Acc (±5%) | 0.0% |
| R² (3/4"~3/8") | -0.824 |

**Test Results (held out):**
| Metric | ค่า |
|--------|-----|
| MAE (avg) | **7.09%** |
| Per-sieve Acc (±5%) | 55.0% |
| Sample Acc (±5%) | 0.0% |
| R² (3/4"~3/8") | -0.341 |

**Per-sieve (Val):**
| Sieve | MAE | R² | Acc |
|---|---|---|---|
| 3/4" | 8.54% | -1.000 | 28.6% |
| 1/2" | 16.16% | -0.683 | 14.3% |
| 3/8" | 13.48% | -0.789 | 38.1% |
| No4 | 3.45% | -0.238 | 76.2% |
| No8 | 2.92% | -1.000 | 81.0% |
| Pan | 1.74% | N/A | 95.2% |

#### Model B — Aggregate 3_8inch (train 28 / val 8 / test 4)

| Metric | Val | Test |
|--------|-----|------|
| MAE | 1.51% | 2.60% |
| Per-sieve Acc | 91.7% | 91.7% |
| Sample Acc | 75.0% | 75.0% |

---

### Run 08 — 2026-06-25 (CBAM + Multi-Task)

**Script:** aggnet_dataset3.py (EfficientNet-B0 + CBAM + Multi-Task)
**Dataset:** 145 samples, splits.json (same split as Run 07)

**Config ที่เปลี่ยนจาก Run 07:**
- เพิ่ม CBAM (Channel + Spatial Attention) หลัง EfficientNet features
- เพิ่ม Multi-Task heads: Gradation class + Production Ratio (Model A)
- Total params: 4,723,641 (vs 4,352,834 เดิม, +370K จาก CBAM + MT heads)

#### Model A — Aggregate 3_4inch (CBAM + Multi-Task)

**Stopped at:** Phase2 ep 60 (total 90), early stopping
**Best Val Loss:** 0.01104

**Validation Results:**
| Metric | Run 07 | Run 08 | Change |
|--------|--------|--------|--------|
| MAE (avg) | 7.72% | **6.97%** | **-0.75** |
| Per-sieve Acc | 55.6% | 54.0% | -1.6 |
| Sample Acc | 0.0% | **9.5%** | **+9.5** |
| R² | -0.824 | **-0.430** | **+0.394** |

**Test Results (held out):**
| Metric | Run 07 | Run 08 | Change |
|--------|--------|--------|--------|
| MAE (avg) | 7.09% | 7.61% | +0.52 |
| Per-sieve Acc | 55.0% | 58.3% | +3.3 |
| Sample Acc | 0.0% | 0.0% | - |
| R² | -0.341 | -0.435 | -0.094 |

**Per-sieve improvement (Val):**
| Sieve | Run 07 MAE | Run 08 MAE | Change |
|---|---|---|---|
| 3/4" | 8.54% | 8.47% | -0.07 |
| 1/2" | 16.16% | **12.88%** | **-3.28** |
| 3/8" | 13.48% | **11.01%** | **-2.47** |
| No4 | 3.45% | 3.91% | +0.46 |
| No8 | 2.92% | 3.45% | +0.53 |
| Pan | 1.74% | 2.11% | +0.37 |

#### Model B — Aggregate 3_8inch (CBAM only, ไม่มี Multi-Task)

| Metric | Run 07 Val | Run 08 Val | Run 08 Test |
|--------|-----------|-----------|-------------|
| MAE | 1.51% | 2.67% | 4.09% |
| Per-sieve Acc | 91.7% | 83.3% | 75.0% |
| Sample Acc | 75.0% | 50.0% | 50.0% |

**วิเคราะห์:**
- **Model A**: CBAM + Multi-Task ช่วย 1/2" (-3.28pp) และ 3/8" (-2.47pp) อย่างชัดเจน — sieve ที่ยากที่สุด
- Sample Acc > 0% ครั้งแรก (9.5%) — เริ่มมี sample ที่ผ่าน QC tolerance ได้
- R² ดีขึ้นจาก -0.82 → -0.43 — ยังติดลบแต่ใกล้ 0 มากขึ้น (เริ่มเรียนรู้ pattern)
- Test MAE สูงกว่า val เล็กน้อย (7.61 vs 6.97) — test set เล็ก (10 samples) ทำให้ variance สูง
- **Model B**: MAE เพิ่มขึ้นเล็กน้อย — dataset 3_8inch ส่วนใหญ่มาจาก source เดียว (สานนท์โรง 2) อาจไม่ได้ประโยชน์จาก CBAM

**ขั้นตอนถัดไป:**
- [x] ~~อัปเดต Web App ให้ใช้ CBAM + Multi-Task model~~ → ทำแล้ว (ดูด้านล่าง)
- [ ] **เพิ่มข้อมูล** — ยังเป็นตัวช่วยหลัก โดยเฉพาะ fine content สูง (1/2">55%) และ coarse มาก (3/4"<70%)
- [ ] Tune multi-task loss weights (w_grad, w_prod)
- [ ] Attention map visualization

---

### Web App Update — 2026-06-25

#### 1. อัปเดต Model Architecture ใน app_aggnet_qc.py
| จุดที่เปลี่ยน | เดิม | ใหม่ | เหตุผล |
|---|---|---|---|
| Model class | `AggNet` (Custom CNN, inline) | `EfficientNetAggNet` (import จาก aggnet_dataset3.py) | ให้ตรงกับ weights ที่ train ด้วย CBAM+MT |
| Model A loading | `AggNet(num_sieves=6)` | `EfficientNetAggNet(num_sieves=6, multitask=True)` | รองรับ CBAM + 3 heads |
| Model B loading | `AggNet(num_sieves=3)` | `EfficientNetAggNet(num_sieves=3, multitask=False)` | CBAM only |

#### 2. แก้ไข Report Model B (3/8") — ตัด 1" และ 3/4" ออก
| จุดที่เปลี่ยน | เดิม | ใหม่ |
|---|---|---|
| ตาราง Sieve | 7 แถว (1"→Pan) | **5 แถว** (1/2"→Pan) |
| กราฟ Gradation | 7 จุด, title "Coarse Aggregate" | **5 จุด** (1/2"→Pan), title "Fine Aggregate (3/8\")" |
| ASTM/Control limits | ใช้ค่า 3/4" aggregate | ใช้ค่า **#8 stone** (3/8" nominal) |
| Ind. Retain / Cu. Retain | คำนวณจาก 1"=100% | คำนวณจาก **1/2"=100%** เป็นจุดเริ่มต้น |
| Production Ratio | แสดง 3 ช่วง | **ไม่แสดง** (ไม่มีความหมายสำหรับ 3/8") |

#### 3. สถานะ Web App
- ✅ Model A (3/4"): report เหมือนเดิม (7 sieves + Production Ratio)
- ✅ Model B (3/8"): report แก้แล้ว (5 sieves, ไม่มี Production Ratio)
- ✅ ทั้ง 2 models ใช้ EfficientNet + CBAM weights ล่าสุด

---

## สรุปภาพรวม Session 3 (2026-06-25)

### Timeline การพัฒนา

| Run | Architecture | Data | Split | Val MAE | Val Sample Acc | Val R² | หมายเหตุ |
|---|---|---|---|---|---|---|---|
| Run 02 | Custom CNN (7 sieves) | 55 | 80/20 | 9.18% | 0% | -1.0 | 1inch bug |
| Run 03 | Custom CNN (6 sieves) | 55 | 80/20 | 8.60% | 0% | 0.46 | stratified |
| Run 04A | Custom CNN (dual) | 48 | 80/20 | 3.84% | 44.4% | 0.005 | 9 val samples |
| Run 05/06 | EfficientNet-B0 | 65 | 80/20 | 6.16% | 8.3% | -0.263 | curves vary per sample |
| Run 07 | EfficientNet-B0 | 104 | **70/20/10** | 7.72% | 0% | -0.824 | harder val set |
| **Run 08** | **EfficientNet + CBAM + MT** | 104 | **70/20/10** | **6.97%** | **9.5%** | **-0.430** | **1/2" -3.3pp, 3/8" -2.5pp** |

### Best Model ปัจจุบัน (Run 08)
- `/root/AggNet/models/dataset3/aggnet_34_best.pth` → CBAM + Multi-Task, MAE 6.97% (val) / 7.61% (test)
- `/root/AggNet/models/dataset3/aggnet_38_best.pth` → CBAM only, MAE 2.67% (val) / 4.09% (test)

### ความรู้สะสม
1. **1/2" (std=17.9%) และ 3/8" (std=14.5%)** คือ sieve ที่ยากที่สุด — variance สูง, ต้องการ data มากที่สุด
2. **CBAM ช่วย sieve ที่ยาก** — ลด MAE บน 1/2" และ 3/8" ได้ 2-3pp
3. **Multi-Task ช่วย backbone เรียนรู้ feature ดีขึ้น** — R² ดีขึ้น 0.4 จาก multi-task gradient
4. **Test set เล็ก (10 samples) มี variance สูง** — val metrics เชื่อถือได้มากกว่า
5. **Production Ratio ของข้อมูลจริง: 0% ผ่าน ASTM ครบ 3 sieve** — data ในตลาดไม่สมดุลตามมาตรฐาน
6. **น้ำหนักมีผลน้อยมาก** (เปลี่ยน 400→900g ผล %Passing เปลี่ยนไม่ถึง 1%)
7. **Source naming ไม่สม่ำเสมอ** — 39 unique strings → ~25 แหล่งจริง (typo/spacing)

---

## Session 4 — 2026-07-19 (ย้ายแพลตฟอร์ม: SSH → RAILAB Marimo + ตั้ง Git Workflow)

### สิ่งที่ทำในเซสชันนี้

#### 1. ปัญหาต้นทาง
- เซิร์ฟเวอร์ SSH เดิม (`/root/AggNet`) **เชื่อมต่อไม่ได้แล้ว**
- ย้ายมาใช้ **RAILAB Marimo Notebook Platform** (`https://railab.raikmitl.com/notebook/files`) แทน — เข้าถึงไฟล์ผ่าน browser (`My Files`) + Python notebook cell (`My Session`) เท่านั้น ไม่มี terminal/SSH ตรง

#### 2. อัปโหลด & แตกไฟล์ข้อมูล
- อัปโหลด `AggNet.zip` (494.5MB) และ `Dataset3.zip` (245.8MB) ผ่าน Marimo file manager
- แตก zip แล้วเจอ **nested folder ซ้ำ** (`AggNet/AggNet/...`) เพราะคำสั่ง `unzip -d AggNet` ซ้อนกับโฟลเดอร์ชื่อเดียวกันที่อยู่ในตัว zip เอง — แก้ด้วย `mv AggNet/* .` (dotglob) แล้ว `rmdir AggNet` ให้แบนเหลือ `/workspace/AggNet/{code,data,models,outputs,test_set,*.md}`

#### 3. แก้ hardcoded path: `/root/AggNet` → `/workspace/AggNet`
แก้ **15 จุดใน 4 ไฟล์** (แก้ที่ local ก่อน push):

| ไฟล์ | จุดที่แก้ |
|---|---|
| `aggnet_dataset3.py` | `DATA_DIR`, `SAVE_DIR`, `MODEL_DIR`, comment ตัวอย่าง `predict()` |
| `aggnet_multiview.py` | `DATA_DIR`, `SAVE_DIR`, comment ตัวอย่าง `predict()` ×3 |
| `aggnet_single_image.py` | `DATA_DIR`, `SAVE_DIR`, comment ตัวอย่าง `predict()` |
| `app_aggnet_qc.py` | `MODEL_PATH_34`, `MODEL_PATH_38`, `SAVE_DIR` |

#### 4. ตั้ง Git Workflow (local ↔ GitHub ↔ Marimo)
**เหตุผล:** ไม่มี SSH เข้า Marimo โดยตรง แต่ notebook cell รัน Python ได้ → ใช้ `subprocess` ยิง `git pull` แทนได้ (ไม่ต้อง download–edit–upload zip ~500MB ทุกครั้งที่แก้โค้ด)

- Local repo: `D:\KMITL-ROI\Project\AI for Gradation Analysis\AggNet\`
- GitHub private repo: **`https://github.com/Suppachay/aggnet-qc.git`**
- `.gitignore`: track เฉพาะ `code/*.py` + `*.md` — ไม่ track `data/`, `models/`, `outputs/`, `test_set/`, `*.pth`, รูปภาพ, zip
- Marimo (`/workspace/AggNet`): `git init` + `git remote add origin ...` + `git fetch` + `git checkout -f main` (ครั้งแรก) → หลังจากนี้ใช้ `git pull` ผ่าน notebook cell

**ปัญหาที่เจอระหว่างตั้งค่า:**
| ปัญหา | สาเหตุ | วิธีแก้ |
|---|---|---|
| Marimo error "redefines variables from other cells" | Marimo เป็น reactive notebook — ตัวแปร/ฟังก์ชันชื่อเดียวกัน (เช่น `import subprocess`, `def run`) ประกาศซ้ำได้แค่ 1 cell ทั้ง notebook (ต่างจาก Jupyter) | ไม่ import/def ซ้ำ เรียกใช้ตัวที่มีอยู่แล้วจาก cell ก่อนหน้าแทน |
| `git push` timeout แล้ว 403 "denied to Suppachay888" | Windows Git Credential Manager cache คนละ GitHub account กับเจ้าของ repo (`Suppachay`) — cache อยู่ใน interactive desktop session ที่เครื่องมือ automation มองไม่เห็น | user logout/login GitHub เป็น account ที่ถูกต้องเองในเครื่อง แล้ว push สำเร็จ |

#### 5. สถานะปัจจุบัน (จบเซสชัน)
- ✅ Local, GitHub, Marimo sync กันแล้ว — `git status` สะอาดทั้ง 2 ฝั่ง, commit `8f49d34`
- ✅ Path ทุกไฟล์ชี้ไป `/workspace/AggNet/...` ถูกต้อง
- ✅ รัน training จริงบนแพลตฟอร์มใหม่แล้ว (ดู Run 09 ด้านล่าง) — พบว่า user เก็บข้อมูลเพิ่มเป็น 237 samples ระหว่างทาง (ไม่ใช่แค่ 147 ที่คาดไว้ตอนแรก)
- ⚠️ GitHub แจ้งเตือนรหัสผ่านบัญชี `Suppachay` อยู่ในลิสต์รหัสผ่านที่ใช้ซ้ำเยอะ — ต้องเปลี่ยนก่อน 18 ส.ค. 2026 (ที่ github.com/settings/security) **ยังไม่ได้เปลี่ยน**

---

#### 6. Dataset โต 145 → 237 samples + สร้าง `splits.json` ใหม่

ระหว่างย้ายแพลตฟอร์ม user เก็บข้อมูลเพิ่มเอง ทำให้ `data/dataset3/labels.csv` มี **237 samples ดิบ** (238 แถวรวม header) — มากกว่า 145 samples เดิมของ Session 3 ค่อนข้างมาก

| ประเภท | จำนวนดิบ | หลัง dedup |
|---|---|---|
| Aggregate 3_4inch | 166 | 164 |
| Aggregate 3_8inch | 70 | 70 |
| Aggregate 1 inch | 1 | 1 |
| **รวม** | 237 | **235** |

`splits.json` เดิม (สำหรับ 145 samples) **หายไปพร้อมกับเซิร์ฟเวอร์เก่า** ไม่มีอยู่ทั้งบน local และ Marimo และไม่มีสคริปต์สร้าง split เก็บไว้ใน repo (ทำแบบ ad-hoc บนเซิร์ฟเวอร์เดิม ไม่เคยบันทึกเป็นไฟล์)

**สร้างใหม่:** `code/make_splits.py` — source-aware split โดย**แบ่งสัดส่วน 70/20/10 ภายในแต่ละ Source group** (ไม่ใช่ assign ทั้ง group ให้ split เดียวแบบ atomic) เพราะ Model B มีแค่ 4 sources ครอบคลุม 70 samples — ถ้า assign ทั้ง group จะหยาบเกินไป บาง split ได้ 0 sample เลย (ลองแล้วพบปัญหานี้จริงก่อนเปลี่ยนวิธี) กลุ่มที่มี ≤2 samples ไปอยู่ train ทั้งหมด (แบ่งไม่ได้อยู่แล้ว)

**ผลลัพธ์:**
| Model | Train | Val | Test |
|---|---|---|---|
| A (3_4inch) | 126 | 27 | 11 |
| B (3_8inch) | 50 | 14 | 6 |
| C (1inch) | 1 | 0 | 0 |

`splits.json` เพิ่ม exception ใน `.gitignore` ให้ track ผ่าน git ด้วย (เป็นไฟล์เล็ก จำเป็นต่อการ reproduce) — ต่างจาก `data/` ที่เหลือซึ่งยัง ignore ทั้งหมด

---

#### 7. Marimo/subprocess gotcha: background process ค้าง (hang) ตลอดกาล

ตอนสั่ง train แบบ background ครั้งแรกด้วย `subprocess.run([...], capture_output=True)` + `nohup ... &` — **cell ค้างไม่จบเลย** แม้ training จริงจะเริ่มทำงานไปแล้วก็ตาม

**สาเหตุ:** `capture_output=True` เปิด pipe ดัก stdout/stderr ของ `bash -lc` — pipe จะไม่ปิด (EOF) จนกว่า **ทุก process ที่ inherit file descriptor นั้น** จะปิดหมด แม้ backgrounded process จะ redirect ตัวเองไปไฟล์แล้ว ก็ยังมีโอกาสค้าง fd เดิมไว้ ทำให้ `subprocess.run()`/`.communicate()` รอ EOF ตลอดกาล — เป็น gotcha ที่รู้จักกันดีของ Python `subprocess` + background job ไม่เกี่ยวกับ Marimo โดยตรง

**วิธีแก้:** ฟังก์ชันแยกสำหรับ launch background process โดยเฉพาะ ไม่ใช้ `capture_output=True`:
```python
def launch_bg(cmd):
    subprocess.run(["bash", "-lc", cmd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL)
```
ใช้คู่กับ `run()` (helper เดิมที่ใช้ `capture_output=True` ได้ปกติสำหรับคำสั่งที่ไม่ได้ background เช่น `tail`, `grep`, `ps aux`)

**บทเรียนเพิ่มเติม:** ถ้า cell ที่ launch ค้างอยู่ ให้กด **Stop/Interrupt cell นั้นตรงๆ** — ตัว process จริงที่ `nohup` ไปแล้วจะไม่ตายตาม เพราะ detach จาก cell ไปแล้ว (ยืนยันแล้วว่า reconnect/restart kernel ของ Marimo ก็ไม่กระทบ process ที่ nohup ไว้เช่นกัน — คนละ process กับตัว notebook kernel)

---

### Run 09 — 2026-07-19 (Run แรกบน RAILAB Marimo, 237 samples, ±10% tolerance)

**Script:** `/workspace/AggNet/code/aggnet_dataset3.py` (โค้ดเดิมจาก Run 08 ไม่เปลี่ยน architecture)
**Dataset:** 237 samples ดิบ / 235 หลัง dedup (`data/dataset3`, `splits.json` สร้างใหม่ตามข้อ 6)
**Hardware:** NVIDIA A100-SXM4-80GB (RAILAB Marimo GPU session)

⚠️ **หมายเหตุสำคัญ:** รอบนี้ script print ค่า Accuracy ที่ **tolerance ±10%** (Run 08 และก่อนหน้าใช้ ±5%) — **MAE และ R² เทียบกับ Run 08 ได้ตรงๆ แต่ Accuracy เทียบกันไม่ได้โดยตรง** (ต้องเช็คใน code ว่า threshold ถูกเปลี่ยนตอนไหน/ทำไม ยังไม่ได้ตรวจ)

#### Model A — Aggregate 3_4inch (train 126 / val 27 / test 11)
**Stopped at:** epoch 140 (early stopping) · **Best Val Loss:** 0.00767

| Metric | Run 08 (145s) | **Run 09 (237s)** | เทียบกันได้ไหม |
|---|---|---|---|
| Val MAE | 6.97% | **5.49%** | ✅ ตรงกัน — ดีขึ้น |
| Val R² | -0.430 | **0.048** | ✅ ตรงกัน — ข้าม 0 ครั้งแรก |
| Val Per-sieve Acc | 54.0% (±5%) | 75.9% (±10%) | ❌ tolerance ต่างกัน |
| Val Sample Acc | 9.5% (±5%) | 22.2% (±10%) | ❌ tolerance ต่างกัน |
| Test MAE | 7.61% | 7.58% | ✅ ตรงกัน — ทรงตัว |
| Test R² | -0.435 | **-0.019** | ✅ ตรงกัน — ดีขึ้นมาก |

**Per-sieve (Val):**
| Sieve | MAE | R² | Acc(±10%) |
|---|---|---|---|
| 3/4" | 5.81% | 0.068 | 85.2% |
| 1/2" | 12.46% | 0.111 | 29.6% |
| 3/8" | 11.11% | -0.035 | 44.4% |
| #4 | 2.05% | — | 96.3% |
| #8 | 1.01% | — | 100.0% |
| Pan | 0.47% | — | 100.0% |

**Per-sieve (Test):**
| Sieve | MAE | R² | Acc(±10%) |
|---|---|---|---|
| 3/4" | 11.05% | -0.281 | 63.6% |
| 1/2" | 19.14% | 0.011 | 9.1% |
| 3/8" | 13.06% | 0.213 | 27.3% |
| #4 | 1.24% | — | 100.0% |
| #8 | 0.56% | — | 100.0% |
| Pan | 0.40% | — | 100.0% |

#### Model B — Aggregate 3_8inch (train 50 / val 14 / test 6)
**Stopped at:** epoch 314 (early stopping) · **Best Val Loss:** 0.00141

| Metric | Run 08 (40s) | **Run 09 (70s)** |
|---|---|---|
| Val MAE | 2.67% | **2.37%** |
| Val R² | ไม่ระบุ | 0.323 |
| Test MAE | 4.09% | **2.31%** — ดีขึ้นชัดเจน |
| Test R² | ไม่ระบุ | -1.0 *(metric นี้คำนวณเฉพาะ 3/4"~3/8" ซึ่ง Model B ไม่ predict — ค่า -1.0 ไม่มีความหมาย ไม่ใช่สัญญาณแย่จริง)* |

**Per-sieve (Val):** #4 4.77% (R²0.293, 92.9%) · #8 1.49% (R²0.353, 100%) · Pan 0.84%
**Per-sieve (Test):** #4 4.80% (83.3%) · #8 1.22% (100%) · Pan 0.91%

#### Model C — Aggregate 1 inch
Skip อัตโนมัติเหมือนเดิม (train=1 sample < 3)

**สรุป:** ข้อมูลที่เพิ่มขึ้น (145→237) ช่วยทั้ง MAE และ R² ดีขึ้นในทุกจุดที่เทียบกันได้ตรงๆ — Model A เริ่มมี R² เป็นบวกใน val set เป็นครั้งแรก **แต่จุดยากยังเป็นจุดเดิม: 1/2" (MAE 12.46%) และ 3/8" (MAE 11.11%)** ไม่ขยับมากนัก แปลว่าข้อมูลที่เพิ่มมายังไม่ได้ตรงจุดที่ขาด (ต้องเพิ่ม sample ที่ 1/2"/3/8" ค่าเยอะ/แปลกโดยเฉพาะ)

**ขั้นตอนถัดไปที่แนะนำ:**
- [ ] เช็คว่าทำไม accuracy tolerance เปลี่ยนจาก ±5% เป็น ±10% ในโค้ด (ตั้งใจเปลี่ยนหรือ default เดิมอยู่แล้ว) — ถ้าจะเทียบผลในอนาคตต้องรู้ค่าที่ใช้แน่ชัด
- [ ] เพิ่มข้อมูล 1/2" และ 3/8" ที่ variance สูงโดยเฉพาะ (ยังเป็นจุดอ่อนต่อเนื่องมาตั้งแต่ Session 3)

---

#### 8. Deploy Web App (`app_aggnet_qc.py`) บนแพลตฟอร์มใหม่

**ปัญหาที่เจอ:**
| ปัญหา | วิธีแก้ |
|---|---|
| `ModuleNotFoundError: No module named 'flask'` | `pip install flask reportlab` (environment ใหม่ไม่มี 2 package นี้ — ได้ flask 3.1.3, reportlab 5.0.0) |
| ไม่มีทาง expose port 5000 ออกสู่ภายนอกจาก RAILAB UI | เช็ค settings ทุกจุดของ Marimo (Display, Packages, Runtime, AI, Labs) ไม่มี Network/Ports section เลย — สรุปว่าแพลตฟอร์มนี้ไม่มี built-in port forwarding |

**ทางแก้ที่ใช้ได้: Cloudflare Tunnel (cloudflared)** — ดาวน์โหลด binary ทางการจาก GitHub release, รัน `cloudflared tunnel --url http://localhost:5000` แบบ background (ด้วย `launch_bg()`) ได้ public HTTPS URL แบบไม่ต้องสมัครบัญชี (`*.trycloudflare.com`)

⚠️ **ข้อจำกัดของ quick tunnel:** URL เป็นแบบชั่วคราว เปลี่ยนทุกครั้งที่รัน `cloudflared` ใหม่ ไม่มี auth ใดๆ (public เต็มที่) และหายไปทันทีถ้า process/session ถูกปิด — **เหมาะสำหรับ demo/ทดสอบเท่านั้น ไม่เหมาะ production**

**สถานะ:** App โหลด Run 09 models (`aggnet_34_best.pth`, `aggnet_38_best.pth`) ผ่าน CUDA สำเร็จ, ตอบ HTTP 200 — ยังไม่ได้ทดสอบ upload ภาพจริงผ่าน browser หรือเช็คว่า PDF report generate ได้ปกติไหม (Session 3 เคยมีปัญหา ReportLab กับ OpenSSL บนเซิร์ฟเวอร์เก่า ต้อง patch — ยังไม่ยืนยันว่า reportlab 5.0.0 บน environment ใหม่นี้มีปัญหาเดิมไหม)

#### 9. แผน Production Deployment (คุยแล้ว ยังไม่ได้ทำ)

Setup ปัจจุบัน (Flask dev server + cloudflared quick tunnel) เป็น prototype เท่านั้น ไม่เหมาะให้ลูกค้าใช้จริง — สรุปคำแนะนำที่คุยไว้:

| หัวข้อ | คำแนะนำ |
|---|---|
| Hosting | Fly.io / Google Cloud Run / Render — deploy จาก GitHub repo (`Suppachay/aggnet-qc`) ตรงๆ ผ่าน Dockerfile, HTTPS ฟรี, จ่ายตาม usage |
| GPU | **ต้องการแค่ตอน train เท่านั้น** — inference (EfficientNet-B0 forward pass 1 ภาพ) เร็วพอบน CPU (<1 วิ) ไม่ต้องมี GPU serving ตลอดเวลา |
| Auth | เริ่มจาก **HTTP Basic Auth ที่ nginx/reverse proxy** (ง่ายสุด ไม่ต้องแก้โค้ด) — ถ้าต้องแยกบัญชีลูกค้า/audit log ค่อยอัปเกรดเป็น Flask-Login ทีหลัง |

**ขั้นตอนถัดไป:**
- [ ] ตัดสินใจ hosting platform แล้วเขียน Dockerfile + deploy config
- [ ] ตั้ง Basic Auth ก่อนเปิดให้ใครใช้จริง
- [ ] ทดสอบ upload ภาพจริงผ่าน web app (ยังไม่ทำใน session นี้)
- [ ] เช็คว่า tolerance ±10% ใน Run 09 ตั้งใจเปลี่ยนหรือเปล่า
- [ ] เพิ่มข้อมูล 1/2"/3/8" ที่ variance สูงต่อ
- [ ] เปลี่ยนรหัสผ่าน GitHub (ค้างมาตั้งแต่ก่อนหน้า)

---

## Session 5 — 2026-08-15 (Data QC + ASTM C33 Analysis + K-Fold CV)

### 1. Dataset โต 237 → 345 raw samples (339 หลัง dedup)

| ประเภท | raw | หลัง dedup |
|---|---|---|
| Aggregate 3_4inch | 242 | 236 |
| Aggregate 3_8inch | 102 | 102 |
| Aggregate 1 inch | 1 | 1 |
| **รวม** | **345** | **339** |

### 2. Data Validation (`code/validate_dataset.py` — เครื่องมือใหม่)

เขียน script ตรวจสอบ labels.csv อัตโนมัติ (missing values, weight/percent range, monotonicity, Aggregate Type consistency, missing images, label-duplicate detection ผ่าน logic เดียวกับ `clean_duplicates()`)

**สิ่งที่แก้ความเข้าใจผิดของตัวเอง:** script แรกรายงาน "102 samples ผิด monotonicity" (`3_4inch < 1_2inch`) — ตรวจสอบแล้วพบว่า**ไม่ใช่ error** เป็น hardcode convention ที่ตั้งใจ 100% consistent สำหรับ `Aggregate 3_8inch` ทุกแถว (1inch=0, 3_4inch=0, 1_2inch=100 เสมอ) ตรงกับที่ skill.md บันทึกไว้อยู่แล้ว

**ปัญหาจริงที่พบ:**
- **ภาพหาย 1 sample**: `Sample_330` (Aggregate 3_4inch, Source=ศิลาธาราโม่6) มี label แต่ไม่มีไฟล์ภาพ — ยืนยันซ้ำอีกครั้งตอน sync ข้อมูลไป Marimo ว่าขาดจริงทั้ง local และ server (`clean_duplicates`/`load_records` จะ skip แถวนี้อัตโนมัติ ไม่ crash)
- **Label ซ้ำเพิ่มใหม่ 4 คู่** (นอกจาก 093=051, 132=049 ที่รู้อยู่แล้ว): 240=227, 259=258, 344=327, 345=326 — ทุกคู่ Source/วันที่ต่างกันแต่ %Passing เหมือนกันเป๊ะทั้ง 6 ค่า สงสัยว่าเป็นการ copy label จาก sample ก่อนหน้ามาใส่ผิดพลาด **ยังไม่ได้ confirm กับทีมเก็บข้อมูล**
- **Source field ไม่สม่ำเสมอหนัก**: 76 unique strings พบกลุ่ม typo/spacing variant ชัดเจนหลายกลุ่ม (เช่น `JOB24 mm` vs `JOB 24 mm.` vs `JOB24 mm"`, สระ/วรรณยุกต์พิมพ์ซ้ำอย่าง `คุ้้งเขาเขียว`) — ไม่กระทบการ train โดยตรงแต่ลด source-diversity ที่แท้จริงต่อ fold ใน `make_splits.py`

### 3. Production Ratio — Model A อัปเดตด้วยข้อมูลใหม่ (236 samples หลัง dedup)

| Sieve | ASTM | Control | Mean (104s เดิม → 236s ใหม่) | In ASTM (เดิม → ใหม่) |
|---|---|---|---|---|
| Retain 3/4" | 25–45% | 35–43% | 12.0% → 11.1% | 6.7% → 6.8% |
| Retain 1/2" | 20–35% | 29–35% | 46.7% → 44.3% | 18.3% → 25.4% |
| Retain 3/8" | 20–55% | 25–33% | 20.2% → 20.9% | 55.8% → 60.6% |
| ผ่านครบทั้ง 3 sieve ใน ASTM | | | 0% → 0% | |

ค่าเฉลี่ยเสถียรมากแม้ data เพิ่มขึ้น 2 เท่ากว่า — ยืนยันว่า retain 3/4" ต่ำกว่า ASTM มาก (ผลิตหินเม็ดใหญ่น้อยไป) เป็น pattern จริงของตลาด ไม่ใช่ sample ผิดปกติ

**Model B:** ยังคำนวณไม่ได้ — ต้องรอ ASTM C33 size class + internal Control range สำหรับ No4/No8 จาก user (ถามไปแล้ว ยังไม่ได้คำตอบ)

### 4. K-Fold Cross-Validation (แทน single train/val/test split)

**เหตุผล:** val set เดิมเล็กเกินไป (Model A ~27 samples, Model B ~14) ทำให้ metric แกว่งสูง แยกไม่ออกว่าการเปลี่ยนแปลงช่วยจริงหรือ noise — ตรงกับ TODO ที่ตั้งไว้ตั้งแต่ Session 3

**Design:** เก็บ test set (10%) แยกไว้ไม่แตะเหมือนเดิม + แบ่ง train/val pool (90%) เป็น 5 fold แทน single split

- `make_splits.py`: เปลี่ยนโครงสร้าง `splits.json` จาก `{train,val,test}` เป็น `{test, folds: [[...]×5]}` — เจอ bug ตอนแรกที่ round-robin แบ่ง fold เริ่ม index 0 ทุก source group ทำให้ fold แรกกอง sample เยอะเกิน (`[91,46,33,29,19]`) แก้โดยหมุน offset ต่อ source group ได้ผล `[45,41,46,42,44]`
- `aggnet_dataset3.py`: แทนที่ `train()` ด้วย `_train_two_phase()` (two-phase training regime เดิม แต่ reusable ทั้งแบบมี val set ปกติ และแบบไม่มี val สำหรับ final retrain) + `train_kfold()` (วน 5 fold → aggregate mean±std → retrain final model บน full pool ด้วย epoch budget = median ของ best epoch จากแต่ละ fold → evaluate บน test set **ครั้งเดียว**) — บันทึกโมเดลสุดท้ายชื่อไฟล์เดิม (`aggnet_34_best.pth`/`aggnet_38_best.pth`) ไม่ต้องแก้ `app_aggnet_qc.py`
- เพิ่ม `K_FOLDS = 5` ใน config
- Local smoke test (`code/_smoke_test_kfold.py`, epoch สั้นมากบน RTX 3050 4.3GB ในเครื่อง) ยืนยัน fold loop + aggregation + final retrain + held-out test eval รันครบไม่ error ก่อน push ไป train จริง

**สถานะ:** เริ่ม train จริงบน Marimo A100 แล้ว (Model A → Model B → Model C skip) — **ยังไม่เสร็จ ณ เวลาบันทึก** รอผลเพื่อบันทึกเป็น Run 10 แยกต่างหาก

### 5. เหตุการณ์ข้อมูลหายบน Marimo (บทเรียนสำคัญ)

โฟลเดอร์ `/workspace/AggNet/data/dataset3` (รูปภาพ + labels.csv) **ถูกลบไปทั้งโฟลเดอร์** (user ลบเองระหว่างเตรียม sync ข้อมูลใหม่) — เพราะ path นี้ไม่ได้ track ผ่าน git (เฉพาะ `splits.json` เท่านั้นที่ track) การลบทำให้ข้อมูลดิบหายไปกับ session โดย git pull กู้คืนไม่ได้

**แก้ปัญหา:** อัปโหลด `dataset3.7z` (362.7MB, 7z ไม่ใช่ zip) ผ่าน Marimo File Manager → ติดตั้ง `p7zip-full` (ไม่มีมาให้ default, `apt-get update` ก่อนถึงจะเจอ package) → แตกไฟล์ (เจอ nested `dataset3/` อีกชั้นเหมือนเคย ต้อง merge เข้า path จริงแทนแตกตรง) → ยืนยันจำนวนตรงกับ local (346 labels.csv, 344/345 ภาพ — ขาด Sample_330 ตรงกับที่รู้อยู่แล้ว)

**บทเรียน:** ข้อมูลดิบใน `data/` บน Marimo **ไม่มี safety net ใดๆ** ถ้าถูกลบ (ไม่อยู่ใน git, ไม่มี auto-backup) — ควรเก็บ zip/7z ต้นฉบับไว้ใน "My Files" เสมอเป็น backup ขั้นต่ำ ไม่ควรลบทิ้งจนกว่าจะยืนยันว่า sync สำเร็จแล้วจริง

### TODO ที่เพิ่มจาก session นี้
- [x] ~~รอผล k-fold training จบ (Model A + B) แล้วบันทึกเป็น Run 10~~ — เสร็จแล้ว ดูด้านล่าง
- [ ] Confirm กับทีมเก็บข้อมูลว่า 4 sample ที่ label ซ้ำใหม่ (240,259,344,345) เป็นของจริงที่กรอกผิด หรือ sample ที่ไม่มีอยู่จริง
- [ ] หาไฟล์ภาพ `Sample_330` หรือลบ row นี้ออกจาก labels.csv ถ้าหาไม่เจอ
- [ ] ขอ ASTM C33 size class + Control range ของ Model B (No4/No8) จาก user เพื่อทำ Production Ratio analysis ให้ครบ
- [ ] พิจารณา normalize ชื่อ Source ที่เป็น typo/spacing variant เดียวกัน (76 unique strings มีซ้ำซ้อนเยอะ)
- [ ] Revoke/regenerate GitHub PAT token (หลุดเป็น plain text ในบทสนทนาตอน push ครั้งก่อน)

---

### Run 10 — 2026-08-16 (5-Fold CV, 339 samples, final model retrain บน full pool)

**Script:** `train_kfold()` ใน `aggnet_dataset3.py` (ครั้งแรกที่ใช้ k-fold แทน single split)
**Dataset:** 345 raw / 339 หลัง dedup — Model A pool 218 (test 18), Model B pool 93 (test 9)
**Hardware:** NVIDIA A100-SXM4-80GB (RAILAB Marimo)

#### Model A — Aggregate 3_4inch

**5-Fold CV (mean ± std ข้าม 5 fold — ตัวเลขที่เชื่อถือได้กว่า single val):**

| Metric | Mean ± Std | Per-fold |
|---|---|---|
| MAE | 5.68% ± 0.40 | 5.65, 6.25, 5.97, 5.41, 5.13 |
| R² | 0.048 ± 0.10 | -0.10, 0.04, 0.03, 0.21, 0.06 |
| Per-sieve Acc (±10%) | 77.5% ± 2.7 | 75.2, 76.0, 75.0, 80.1, 81.4 |
| Sample Acc (±10%) | 29.6% ± 3.4 | 28.9, 29.3, 23.9, 31.7, 34.1 |

Final retrain: Phase 2 epochs = 212 (median ของ best epoch จาก 5 fold) บน pool เต็ม 218 samples

**Test set (held out, final model) — เทียบ Run 09:**

| Metric | Run 09 (235s, single split) | **Run 10 (339s, k-fold)** |
|---|---|---|
| MAE | 7.58% | **5.18%** ✅ |
| R² | -0.019 | **0.398** ✅✅ |
| Per-sieve Acc | 66.7% | **77.8%** ✅ |
| Sample Acc | 9.1% | **33.3%** ✅✅✅ |

**Per-sieve (Test):**
| Sieve | MAE | R² | Acc(±10%) |
|---|---|---|---|
| 3/4" | 7.14% | 0.137 | 72.2% |
| **1/2"** | **9.80%** | **0.578** | 44.4% |
| **3/8"** | **9.59%** | **0.481** | 61.1% |
| #4 | 2.60% | -0.090 | 94.4% |
| #8 | 1.47% | -0.176 | 94.4% |
| Pan | 0.45% | N/A | 100.0% |

🎯 **จุดที่สำคัญที่สุดของ Run 10:** 1/2" และ 3/8" (sieve ที่ยากที่สุด ค้าง MAE สูง/R² ติดลบมาตั้งแต่ Run 05) **ครั้งแรกที่มี R² เป็นบวกชัดเจน** (0.578 และ 0.481) — เป็นสัญญาณว่าโมเดลเริ่มจับ pattern ได้จริง ไม่ใช่แค่ทายค่าเฉลี่ย น่าจะมาจาก 2 ปัจจัยรวมกัน: (1) data เพิ่มจาก 235→339 samples (2) k-fold final retrain ใช้ pool เต็ม 218 samples train (มากกว่า single-split เดิมที่ train แค่ ~164)

#### Model B — Aggregate 3_8inch

**5-Fold CV:** MAE 3.56% ± 0.27 (per-fold: 3.14, 3.66, 3.88, 3.35, 3.74) | R² -0.203 ± 0.27 *(ไม่มีความหมาย — metric นี้คำนวณเฉพาะ 3/4"~3/8" ที่ Model B ไม่ predict)* | Per-sieve Acc 90.3% ± 2.0 | Sample Acc 71.9% ± 4.9

Final retrain: Phase 2 epochs = 50 บน pool เต็ม 93 samples

**Test set:** MAE 3.18% | Per-sieve Acc 92.6% | Sample Acc 77.8% | R² -1.0 (ไม่มีความหมายเหมือนกัน)

**Per-sieve (Test):** #4 6.80% (Acc 77.8%) · #8 1.36% (Acc 100%) · Pan 1.40% (Acc 100%)

⚠️ **เทียบ Run 09 (MAE 2.31%) ดูเหมือนแย่ลง (3.18%) แต่ตีความผิดได้ง่าย:** Run 09 test มีแค่ **6 samples** — เล็กเกินจะเชื่อถือได้ ตอนนี้มี **CV mean 3.56%±0.27% จาก 93 samples** ซึ่งน่าเชื่อถือกว่ามาก ตัวเลข 2.31% เดิมน่าจะเป็นแค่ variance จาก test set เล็ก ไม่ใช่ signal จริงที่โมเดลแย่ลง — **นี่คือประโยชน์ตรงๆ ของการทำ k-fold** ที่ตั้งใจไว้ตั้งแต่ Session 5

#### Model C — Aggregate 1 inch
Skip อัตโนมัติเหมือนเดิม (pool = 1 sample < K_FOLDS+2 = 7)

#### สรุป Run 10
- Model A ดีขึ้นในทุก metric ที่เทียบได้ (MAE, R², ทั้ง Per-sieve และ Sample Accuracy) — **1/2"/3/8" มี R² เป็นบวกครั้งแรก**
- Model B ตัวเลข test แกว่ง (เพราะ test เดิมเล็กเกินไป) แต่ CV metric ที่เชื่อถือได้กว่าบอกว่า performance อยู่ในระดับใกล้เคียงเดิม (MAE ~3.5%, Sample Acc ~72-78%)
- ยืนยันคุณค่าของ k-fold: เผยว่า Run 09's Model B "ดูดี" (2.31%) อาจเป็นแค่โชคจาก test set เล็ก

**ขั้นตอนถัดไป:**
- [ ] เช็คว่า 1/2"/3/8" ที่ดีขึ้นคงอยู่ต่อไหมเมื่อเพิ่ม data รอบหน้า (ยืนยันว่าไม่ใช่ fluke)
- [ ] อัปเดต Web App ให้แน่ใจว่าใช้ model จาก Run 10 (`aggnet_34_best.pth`, `aggnet_38_best.pth` ถูก overwrite แล้วอัตโนมัติ)
- [ ] พิจารณาทำ k-fold ให้ Model C ด้วยเมื่อมีข้อมูล ≥7 samples

---

## Session 6 — 2026-09-02 ~ 2026-09-10 (Marimo session restart + Notebook cleanup)

### 1. Session restart (2026-09-02) — ต้อง deploy ใหม่ทั้งหมด

Marimo session ถูก restart (สาเหตุไม่ทราบแน่ชัด — อาจเป็น platform idle timeout) ทำให้ package ที่เคย `pip install` ไว้ (flask, reportlab) หายไปหมด และ process เดิม (web app, cloudflared tunnel) ตายทั้งคู่ ต้อง deploy ใหม่ตั้งแต่ต้น:
1. `./cloudflared tunnel login` → ใหม่ (cert.pem หาย ต้อง login ใหม่ผ่าน browser)
2. `./cloudflared tunnel create aggnet` + `tunnel route dns aggnet app.aggnet-qc.com` → สร้าง tunnel/DNS ใหม่ (tunnel เดิมหายไปพร้อม session)
3. `pip install flask reportlab` ใหม่
4. เปิดเว็บแอป + tunnel ใหม่

**บั๊กที่เจอระหว่างทาง:** ครั้งแรกที่รัน `./cloudflared tunnel run aggnet` (ไม่ใส่ `--url`) ได้ 503 "No ingress rules were defined" — ต้องใส่ `--url http://localhost:5000` ต่อท้ายเสมอ (จุดนี้เคยพลาดมาก่อนแล้วครั้งนึง ดู skill.md) แก้โดย `pkill -f 'cloudflared tunnel run'` แล้ว relaunch ด้วยคำสั่งที่มี `--url` ครบ

### 2. Notebook cleanup (2026-09-10)

`notebook.py` บน Marimo สะสม cell เก่าจากการ debug/setup/restart หลายรอบมาตลอดโปรเจค (นับแล้วกว่า 65-70% ของ cell ทั้งหมดเป็น diagnostic/duplicate/setup ที่ทำเสร็จไปแล้ว) — ไล่ลบทีละกลุ่มเล็กๆ พร้อมเช็ค PID ของ process จริง (`app_aggnet_qc.py` PID 415, `cloudflared tunnel run --url ... aggnet` PID 1128) ก่อน-หลังทุกรอบเพื่อยืนยันว่าเว็บแอปที่รันอยู่จริงไม่กระทบ

**หมายเหตุสำคัญ:** `notebook.py` **ไม่ track ผ่าน git** (ต่างจาก `code/*.py`) — ก่อนลบต้อง `cp notebook.py notebook_backup_$(date).py` ไว้ก่อนเสมอ ไม่มี safety net อื่น (บทเรียนเดียวกับเหตุการณ์ข้อมูลหาย Session 5)

**สิ่งที่ลบทิ้งไปทั้งหมด:** welcome markdown เริ่มต้น, GPU check เดี่ยว, แนวทาง AggNet.zip เดิม (เลิกใช้ เปลี่ยนไป git sync), `find_dataset3_zip_on_server()`, git init/status ครั้งแรก, เช็ค splits.json แบบ schema เก่า (`train/val/test` — พังไปแล้วตั้งแต่เปลี่ยนเป็น k-fold), grep วิเคราะห์ `train_run09.log` ทั้ง 3 cell, 2 cell ที่ error "CELL NOT RUN" (redefines variables), เซกชันกู้คืนข้อมูล 7z ทั้งหมด (เหตุการณ์ Session 5 ที่แก้เสร็จแล้ว), quick-tunnel ผ่าน `trycloudflare.com` ทั้งชุด (ถูกแทนที่ด้วย named tunnel ถาวร), cell trigger เทรน Run 10 (ผลบันทึกในนี้แล้ว), และทุกความพยายาม launch เว็บแอป/tunnel ที่ล้มเหลวหรือถูกแทนที่ระหว่างทาง

### 3. Notebook.py ที่เหลือ (8 cell) — หน้าที่ของแต่ละตัว

| # | คำสั่งหลัก | หน้าที่ |
|---|---|---|
| 1 | `def run(cmd)` / `def launch_bg(cmd)` | ฐานของทุก cell อื่น — `run()` รันคำสั่ง bash แบบ sync + capture output (ใช้กับคำสั่งที่อยากเห็นผลทันที) ส่วน `launch_bg()` รันแบบ background ผ่าน nohup+devnull (ใช้กับ process ที่ต้องรันค้างตลอด เช่นเว็บแอป/tunnel — กัน bug `capture_output=True` ค้างตลอดกาลเมื่อรวมกับ `&`) |
| 2 | `run("pkill -f 'cloudflared tunnel run' ...")` | ฆ่า tunnel process เก่าก่อนเริ่มใหม่ กัน process ชนกัน |
| 3 | `launch_bg("...cloudflared tunnel run --url http://localhost:5000 aggnet ...")` | เปิด named tunnel ถาวร forward **https://app.aggnet-qc.com** → `localhost:5000` — ต้องมี `--url` เสมอ ไม่งั้น 503 |
| 4 | `run("pip install flask reportlab ...")` | ติดตั้ง package ที่เว็บแอปต้องใช้ (flask=web server, reportlab=สร้าง PDF report) — session reset แล้วหายทุกครั้ง ต้องรันซ้ำ |
| 5 | `launch_bg("...python3 code/app_aggnet_qc.py ...")` | เปิดเว็บแอป AggNet QC จริง โหลด `aggnet_34_best.pth`/`aggnet_38_best.pth` ขึ้น GPU แล้ว serve port 5000 |
| 6 | `run("sleep 5 && cat .../app.log")` | เช็ค log หลัง launch ยืนยันไม่มี error และเห็น "Running on 0.0.0.0:5000" |
| 7 | `run("cp notebook.py notebook_backup_$(date)...")` | สำรอง notebook.py (ไม่ track ผ่าน git) ก่อนแก้ไขครั้งใหญ่ในอนาคต |
| 8 | `run("ps auxww | grep -E 'app_aggnet_qc|cloudflared' ...")` | Health check — เช็คว่า process เว็บแอป+tunnel ยังรันอยู่จริง (ใช้ `auxww` กัน command ถูกตัดสั้น) |

**ลำดับการพึ่งพา:** cell 1 คือฐานของทุกอย่าง → cell 2-3 คือคู่เปิด tunnel → cell 4-5-6 คือสาย install→เปิดแอป→ยืนยันผล → cell 7-8 เป็น utility อิสระ เรียกใช้เมื่อไหร่ก็ได้ไม่ผูกกับ cell อื่น

## Session 7 — 2026-10-11 (Web App Fixes + Dataset4 Preparation + Run 11)

### 1. Web App Fixes (`app_aggnet_qc.py`)

#### 1.1 ลบสูตร FM ออกจาก PDF
| จุด | เดิม | ใหม่ |
|---|---|---|
| ตาราง FM | 3 column (ชื่อ / ค่า / สูตร `FM = Σ%Cu.Ret...`) | 2 column (ชื่อ / ค่า เท่านั้น) |
| colWidths | `[60mm, 25mm, 95mm]` | `[60mm, 25mm]` |

#### 1.2 Thai Font Support ใน PDF
- ปัญหา: ชื่อ Source ภาษาไทย (เช่น "กิจวานิจ") แสดงผลเพี้ยน/ขาดใน PDF เพราะ `Helvetica` ไม่รองรับ Unicode Thai
- แก้ไข: ดาวน์โหลด `Sarabun-Regular.ttf` (90,220 bytes จาก Google Fonts) ไปไว้ที่ `/workspace/AggNet/code/Sarabun-Regular.ttf` และ register กับ `pdfmetrics` ของ ReportLab
- ใช้ `_THAI_FONT` (= `'Sarabun'` ถ้ามีไฟล์ ไม่งั้น fallback เป็น `'Helvetica'`) ใน `style_header` และ `style_small`

⚠️ **Sarabun-Regular.ttf ไม่อยู่ใน git** (ขนาดเล็กแต่ binary) — ถ้า container restart ต้องดาวน์โหลดใหม่:
```python
run("curl -sL 'https://fonts.gstatic.com/s/sarabun/v15/DtVmJx26TKEr37c9YK5sulwm6gDXvwE.ttf' "
    "-o /workspace/AggNet/code/Sarabun-Regular.ttf")
```

#### 1.3 Default Tested Time = เวลาปัจจุบัน
- HTML: เอา `value="08:00"` ออกจาก `<input type="time" id="tested_time">`
- JavaScript: set เวลาปัจจุบันตอน page load ด้วย `new Date().getHours()/getMinutes()`
- Flask backend: `request.form.get('tested_time', '08:00')` ยังใช้ fallback '08:00' เหมือนเดิม (กรณี form ไม่มี field นี้)

---

### 2. Dataset4 Preparation (489 samples → 486 usable)

| ข้อมูล | ค่า |
|---|---|
| ไฟล์ดิบ | `labels.xlsx` (489 rows) + Sample_001–Sample_489.jpg |
| JPG จริง | 486 ไฟล์ (ขาด Sample_330, Sample_354, Sample_421 — มี label แต่ไม่มีภาพ) |
| หลัง drop 3 rows | **486 samples usable** |
| หลัง dedup | **469 samples** (ลบ label ซ้ำ 17 rows) |

| ประเภท | จำนวนหลัง dedup |
|---|---|
| Aggregate 3_4inch | 333 |
| Aggregate 3_8inch | 135 |
| Aggregate 1 inch | 1 |

**splits.json dataset4 (5-fold CV, test 10%):**
| Model | Test | Pool | Folds |
|---|---|---|---|
| model_a (3_4inch) | 26 | 307 | [61,64,63,60,59] |
| model_b (3_8inch) | 12 | 123 | [25,25,25,24,24] |
| model_c (1inch) | 0 | 1 | skip (too few) |

**ไฟล์ที่ commit เข้า git:** `.gitignore` (เพิ่ม exception dataset4), `data/dataset4/labels.csv`, `data/dataset4/splits.json`
**รูปภาพ:** upload ผ่าน Google Drive → `gdown` ดาวน์โหลดตรงบน Marimo (564MB zip) → unzip ด้วย Python `zipfile` (ไม่มี `unzip` binary บน container)

**Training script:** `code/aggnet_dataset4.py` — copy ของ `aggnet_dataset3.py` โดย sed แทนที่ path `dataset3` → `dataset4` ทั้งหมด ไม่เปลี่ยน architecture หรือ hyperparameter

---

### Run 11 — 2026-10-11 (5-Fold CV, Dataset4, 469 samples) ✅

**Script:** `/workspace/AggNet/code/aggnet_dataset4.py`
**Dataset:** 486 samples raw / 469 หลัง dedup — `data/dataset4/splits.json`
**Hardware:** NVIDIA A100-SXM4-80GB (RAILAB Marimo)
**Status:** ✅ เสร็จสมบูรณ์

#### Model A — 3/4" (3_4inch)
Pool: 307 samples | Test (held out): 26

**5-Fold CV:**
| Metric | Mean ± Std | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| MAE (%) | 5.217 ± 0.401 | 4.81 | 4.85 | 5.70 | 5.03 | 5.70 |
| R² | 0.042 ± 0.075 | 0.14 | 0.12 | −0.02 | −0.05 | 0.02 |
| Per-sieve Acc (%) | 81.124 ± 2.217 | 82.79 | 83.85 | 79.63 | 81.67 | 77.68 |
| Sample Acc (%) | 42.533 ± 5.036 | 42.62 | 51.56 | 42.86 | 38.33 | 37.29 |

**Final retrain (307 samples, Phase 2 median = 50 epochs):**
| Metric | ค่า |
|---|---|
| MAE (avg) | 5.98% |
| Per-sieve Acc (±10%) | 76.3% |
| Sample Acc (±10%) | 34.6% |
| R² | 0.0306 |
| Model saved | `models/dataset4/aggnet_34_best.pth` ✅ |

#### Model B — 3/8" (3_8inch)
Pool: 123 samples | Test (held out): 12

**5-Fold CV:**
| Metric | Mean ± Std | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| MAE (%) | 3.066 ± 0.818 | 3.01 | 2.44 | 2.84 | 2.40 | 4.63 |
| R² | −0.150 ± 0.318 | 0.06 | −0.02 | 0.01 | −0.01 | −0.78 |
| Per-sieve Acc (%) | 92.089 ± 5.534 | 94.67 | 97.33 | 90.67 | 95.83 | 81.94 |
| Sample Acc (%) | 79.567 ± 11.839 | 84.0 | 92.0 | 76.0 | 87.5 | 58.33 |

**Final retrain (123 samples, Phase 2 median = 66 epochs):**
| Metric | ค่า |
|---|---|
| MAE (avg) | 4.17% |
| Per-sieve Acc (±10%) | 91.7% |
| Sample Acc (±10%) | 75.0% |
| R² | −0.2080 |
| Model saved | `models/dataset4/aggnet_38_best.pth` ✅ |

#### Model C — 1" (1inch)
- **SKIP** — มีเพียง 1 sample ใน pool → รอเพิ่มข้อมูล

**สังเกต:**
- Model A (3/4") CV MAE ~5.2% ดีกว่า dataset3 (ยังต้องเปรียบเทียบ) แต่ Sample Acc ต่ำ ~42% เพราะข้อมูล 3_4inch มาจากหลาย source และ curve shape ต่างกัน
- Model B (3/8") ผลดีมาก CV MAE ~3.1%, Sample Acc ~80% — เพราะข้อมูล 3_8inch เป็น single-source และ gradation ค่อนข้าง consistent
- Fold 5 ของ Model B มี MAE สูงกว่าปกติ (4.63%) และ R²=-0.78 — อาจเป็น distribution shift ใน fold นั้น
- R² ต่ำ/ติดลบในหลาย fold เพราะ variance ของ gradation curve ต่างกันมากระหว่าง source groups

**ขั้นตอนถัดไป:**
- [ ] อัปเดต `app_aggnet_qc.py` ให้ MODEL_PATH ชี้ไปที่ `models/dataset4/`
- [ ] Push web app update ขึ้น GitHub → git pull บน Marimo → restart app

---

### ปัญหาที่เจอใน Session 7

| ปัญหา | สาเหตุ | วิธีแก้ |
|---|---|---|
| RAILAB upload ไฟล์ล้มเหลว (Failed to upload file) | ZIP 564MB เกิน size limit ของ Marimo file manager | ใช้ Google Drive + gdown download บน Marimo แทน |
| `unzip` command not found | Container ไม่มี binary | ใช้ Python `zipfile.ZipFile` แทน |
| `validate_dataset.py` ไม่มี | ไม่ได้ commit ไว้ใน repo (อยู่แต่บน Marimo เดิม) | ตรวจสอบ dataset ด้วย Python inline แทน |
| `aggnet_dataset4.py` ไม่รับ `--data_dir` argument | Script ใช้ hardcoded path ไม่มี argparse | สร้าง copy ใหม่ด้วย `sed` แทนที่ path ทั้งหมด |
| RAILAB ล่ม (ERR_CONNECTION_RESET) ระหว่างทำงาน | Server-side ชั่วคราว | รอ reload |
| `launch_bg()` cell ค้าง >25 นาทีตอน launch web app | `launch_bg` ใช้ `subprocess.run()` — redirect `> app.log` ทำให้ pipe ไม่ปิดจนกว่า process จะตาย (blocking) | ใช้ `os.system("nohup ... > app.log 2>&1 &")` แทน — return ทันที |
| Port 5000 already in use ตอน restart app | Old process จาก session ก่อนยังรันอยู่ | `subprocess.run(["pkill", "-f", "app_aggnet_qc"])` (`fuser` ไม่มีบน container นี้) |
| Marimo error "redefines variables from other cells" | ตัวแปร `result` นิยามซ้ำใน cell-11 | เปลี่ยนชื่อตัวแปรใน cell ใหม่ (เช่น `pull_out`) |

<!-- เพิ่ม Run ใหม่ด้านล่างนี้ -->

---

## Session 8 — 2026-10-22 (Web App Features: History, PDF, doc_no, Sort, Date Fix)

### สรุปการเปลี่ยนแปลงทั้งหมด

#### 1. Placeholder ชื่อแหล่งหิน
- เปลี่ยน `<input placeholder>` จาก `"ART CONCRETE COMPANY LIMITED"` → `"เช่น บริษัท ศิลาสานนท์ จำกัด"`

#### 2. ระบบบันทึก DB (bug fix)
- **Bug:** `/analyze` route ใช้ `image.filename` แต่ตัวแปรชื่อ `file` → `NameError: name 'image' is not defined`
- **Fix:** เปลี่ยนเป็น `image_filename = file.filename`

#### 3. History Page — ฟีเจอร์ครบ
เพิ่ม route และปุ่มใหม่ 4 อย่าง:
| Route | Method | ฟังก์ชัน |
|---|---|---|
| `/history/<id>/detail` | GET | ดูผลละเอียด (JSON → modal) |
| `/history/<id>/pdf` | GET | ดาวน์โหลด PDF จาก DB |
| `/history/<id>/reanalyze` | POST | วิเคราะห์ใหม่ด้วยภาพใหม่ อัพเดต DB เก่า |
| `/history/<id>/delete` | POST | ลบ record |

- ลบ column #4 (%ผ่าน) และ #8 (%ผ่าน) ออกจาก history table

#### 4. เวลา 12h AM/PM + Timezone UTC+7
- เพิ่ม `to_12h(time_str)` helper: แปลง `HH:MM` → `12:15 PM`
- ใช้กับ PDF, CSV export, history table
- แก้ timezone: เพิ่ม `SET TIME ZONE 'Asia/Bangkok'` ใน `get_conn()` ของ db.py → เวลาใน DB ถูกต้องเป็น UTC+7

#### 5. ระบบเลขที่เอกสาร (doc_no)
- format: `{YEAR}-{SEQ:04d}` เช่น `2026-0001` นับต่อเนื่องต่อปีต่อบริษัท
- `generate_doc_no(company_id)` ใน db.py — นับจาก COUNT ใน DB ปีปัจจุบัน
- บันทึกลง `analyses.doc_no` (เพิ่ม column ด้วย `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`)
- แสดงใน: column หน้า history, detail modal, มุมบนขวาของ PDF

#### 6. Sort ที่หัวตาราง History
- คลิกหัว column: `#`, `เลขที่`, `วันที่-เวลา`, `ประเภทหิน`, `แหล่ง`, `FM` → sort ได้
- คลิกซ้ำ = reverse sort (toggle asc/desc)
- ใช้ client-side JS `sortTable(col)` — ไม่ต้อง reload หน้า

#### 7. บันทึก tested_date และ tested_time ลง DB
- **ปัญหา:** user เลือกวันที่ 21 แต่ history แสดง 22 (วันที่ `analyzed_at = NOW()`)
- **Fix:** เพิ่ม column `tested_date DATE` และ `tested_time VARCHAR(20)` ใน analyses table
- บันทึกจากฟอร์มใน `/analyze` route → ส่งไป `save_analysis(tested_date, tested_time)`
- History table และ history PDF ใช้ `tested_date`/`tested_time` แทน `analyzed_at` (fallback ถ้า NULL)
- Date filter ใช้ `COALESCE(tested_date, analyzed_at::date)` เพื่อค้นหาด้วยวันที่ที่ผู้ใช้เลือก

---

### ไฟล์ที่เปลี่ยน

| ไฟล์ | การเปลี่ยนแปลง |
|---|---|
| `code/app_aggnet_qc.py` | placeholder, to_12h(), generate_pdf(doc_no), /analyze route, history routes ครบ, sort JS, tested_date/time ใน history |
| `code/db.py` | get_conn() timezone, INIT_SQL (doc_no, tested_date, tested_time), generate_doc_no(), save_analysis(), update_analysis(), get_analyses(), delete_analysis(), date filter COALESCE |

### Cloudflare Named Tunnel
- URL ถาวร: `app.aggnet-qc.com`
- ใช้ named tunnel ผ่าน token: `cloudflared tunnel run --token <TOKEN>`
- Token อาจหมดอายุ — ถ้า Error 1033 ให้กด **Rotate token** ใน Cloudflare dashboard แล้วใช้ token ใหม่
- ⚠️ RAILAB reset session → ต้อง download cloudflared + start tunnel + start Flask ใหม่ทุกครั้ง

### ปัญหาที่เจอใน Session 8

| ปัญหา | สาเหตุ | วิธีแก้ |
|---|---|---|
| DB save error: `name 'image' is not defined` | typo ในโค้ด ใช้ `image.filename` แทน `file.filename` | แก้เป็น `file.filename` |
| Cloudflare Error 1033 | Named tunnel token expired/invalid | Rotate token ใน dashboard แล้วรัน tunnel ด้วย token ใหม่ |
| Marimo "redefines variables" สำหรับ `subprocess` | Reactive notebook ห้าม define ซ้ำข้าม cell | Wrap ทุกอย่างใน function |
| `git commit` ล้มเหลว — HEAD.lock | Sandbox sandbox sandbox ขัดกัน | `Remove-Item ".git\HEAD.lock"` ใน PowerShell ก่อน commit |
| วันที่ใน history ผิด (21 → 22) | `analyzed_at = NOW()` ไม่ใช่วันที่ที่ user เลือก | เพิ่ม `tested_date`/`tested_time` column บันทึกจากฟอร์ม |
| Filter วันที่ 21 ไม่เจอ record | Filter ใช้ `analyzed_at` แต่ record มี `tested_date=21, analyzed_at=22` | เปลี่ยน WHERE เป็น `COALESCE(tested_date, analyzed_at::date)` |

---

## Session 9 — 2026-10-23 (CSV Fix, Image in PDF, Lab Label, Dataset Training Workflow)

### สรุปการเปลี่ยนแปลงทั้งหมด

#### 1. CSV Export Fix
- เพิ่มคอลัมน์ `DocNo` เป็นคอลัมน์แรก
- วันที่/เวลาใช้ `tested_date`/`tested_time` (ตรงกับหน้าเว็บ) แทน `analyzed_at`
- fallback กลับ `analyzed_at` ถ้า `tested_date` เป็น NULL

#### 2. รูปภาพใน PDF (Sample Image)
- บันทึกไฟล์ภาพลงดิสก์ชื่อตาม `doc_no`: `uploads/{company_id}/{doc_no}.jpg`
- ฟังก์ชัน `save_image_file(image_file, company_id, doc_no)` และ `get_image_path(company_id, doc_no)`
- PDF แสดงหัว "ภาพตัวอย่างหิน (Sample Image)" พร้อมรูปภาพ 80×60 mm
- **หิน 3/4":** ภาพขึ้นหน้าใหม่ (`PageBreak`) เพราะ content หน้าแรกเต็มจาก Production Ratio table
- **หิน 3/8":** ภาพต่อท้ายหน้าเดิม (`Spacer`)

#### 3. ปุ่ม 📊 Lab Label
- ปุ่ม `📊 Lab` สีม่วง ท้ายทุก row ในตาราง History
- Modal "บันทึก Lab Label (Sieve จริง)":
  - แสดงเลขที่เอกสาร
  - กรอก `%ผ่าน` (ทศนิยม 2 ตำแหน่ง) ทั้ง 7 ตะแกรง (1", 3/4", 1/2", 3/8", #4, #8, Pan)
  - กรอก `น้ำหนักรวม (g)`
- บันทึกลง `label_json` (JSONB) ใน DB ผ่าน route `POST /history/<id>/label`
- DB: `save_label(analysis_id, company_id, label_data)` ใน db.py

#### 4. Script Export ข้อมูลสำหรับ Retrain
- **`code/export_labels_from_db.py`** — ดึง record ที่มี `label_json` จาก DB
  - จับคู่กับรูปภาพจาก `uploads/{company_id}/{doc_no}.jpg`
  - copy รูปภาพไป `data/dataset3/Sample_XXX.jpg`
  - append แถวใหม่เข้า `data/dataset3/labels.csv` (ตรวจ `doc_no` ไม่ให้ซ้ำ รันซ้ำได้ปลอดภัย)
- **Workflow Retrain:**
  ```bash
  python code/export_labels_from_db.py   # export label+ภาพจาก DB
  python code/make_splits.py             # สร้าง splits.json ใหม่
  python code/aggnet_dataset4.py         # fine-tune โมเดล
  # restart Flask → โมเดลใหม่ใช้งานได้ทันที
  ```

#### 5. FM Formula Fix (หิน 3/4")
- **Bug:** สูตร FM ของหิน 3/4" รวม Pan เข้าไปด้วย → ค่า FM สูงเกิน
- **Fix:** 3/4" ไม่รวม Pan, 3/8" รวม Pan เป็นตัวแทน #16 sieve
  ```python
  if '3_8' in agg_type:
      FM = sum(cu_ret[3/8", #4, #8, Pan]) / 100   # รวม Pan
  else:
      FM = sum(cu_ret[3/4", 1/2", 3/8", #4, #8]) / 100  # ไม่รวม Pan
  ```

#### 6. Re-analyze Modal — เพิ่มฟิลด์วันที่/เวลา
- Edit modal มีช่อง `วันที่ทดสอบ` (date picker) และ `เวลาทดสอบ` (time picker)
- JS แปลง `12:15 PM` → `13:15` สำหรับ `<input type="time">` อัตโนมัติ

#### 7. doc_no Duplicate Fix (ลบแล้วสร้างใหม่)
- เดิมใช้ `COUNT(*)` → ลบ record ออกแล้ว COUNT ลด → เลขซ้ำได้
- เปลี่ยนเป็น `MAX(seq)` → เลขใหม่จะต่อจาก MAX เสมอ ไม่ซ้ำ
- พฤติกรรม: ลบเลขสูงสุดแล้วสร้างใหม่ → ได้เลขเดิมกลับมา (ยอมรับได้ เพราะ record เดิมถูกลบแล้ว)

---

### ไฟล์ที่เปลี่ยน

| ไฟล์ | การเปลี่ยนแปลง |
|---|---|
| `code/app_aggnet_qc.py` | save_image_file(), get_image_path(), generate_pdf(image_path), PageBreak สำหรับ 3/4", Lab button, label modal HTML+JS, /history/<id>/label route, FM formula fix, re-analyze modal date/time, CSV export (DocNo+date fix) |
| `code/db.py` | INIT_SQL เพิ่ม `label_json JSONB`, `save_label()`, generate_doc_no() ใช้ MAX |
| `code/export_labels_from_db.py` | สคริปต์ใหม่ — export label+ภาพจาก DB สำหรับ retrain |

### ปัญหาที่เจอใน Session 9

| ปัญหา | สาเหตุ | วิธีแก้ |
|---|---|---|
| `git commit` ล้มเหลว ทุก commit | HEAD.lock / index.lock ถูก lock โดย sandbox | `Remove-Item ".git\HEAD.lock"` และ `index.lock` จาก PowerShell ก่อนทุก commit |
| ภาพใน PDF หิน 3/4" ทับกับ Production Ratio table | content หน้าแรกเต็ม | เพิ่ม `PageBreak()` ก่อนภาพเฉพาะ agg_type 3_4" |

---

## Session 10 — 2026-10-24 (PDF Comparison Report AI vs Lab)

### สรุปการเปลี่ยนแปลงทั้งหมด

#### 1. PDF Comparison Report (`generate_compare_pdf`)

ฟีเจอร์ใหม่: กดปุ่ม "📋 ผลวิเคราะห์" ใน history table → เปิด PDF ใน tab ใหม่ (เฉพาะ record ที่บันทึก Lab แล้ว)

**โครงสร้าง PDF (1 หน้า A4):**
- Header: เลขที่เอกสาร, วันที่, แหล่งหิน, ประเภทหิน, น้ำหนักตัวอย่าง
- ตารางเปรียบเทียบ 5 คอลัมน์: ตะแกรง | AI Predict (%) | Lab จริง (%) | Diff (%) | สถานะ
  - 6 ตะแกรง: 3/4", 1/2", 3/8", #4, #8, Pan (ตัด 1" ออก)
  - Diff > 5% → แถวไฮไลท์สีแดง + "❌ เกิน 5%"
- MAE Summary (compact 1 บรรทัด): `MAE = X.XX% → ดีมาก/พอใช้/ควรปรับปรุง | ตะแกรงผ่าน X/6`
- Dual-line Gradation Chart (Matplotlib → PNG embed ใน PDF):
  - เส้นน้ำเงิน = AI Predict, เส้นเขียว = Lab จริง, พื้นเทา = ASTM Range
  - 3/4": 6 จุด (3/4"–Pan); 3/8": 5 จุด (1/2"–Pan)

#### 2. `generate_compare_chart(ai_vals, lab_vals, agg_type, sieve_names)`

- รับ list ความยาว = len(sieve_names)
- Build lookup dict ก่อน แล้ว filter เฉพาะ `plot_sieves` ตาม agg_type
- **3/4":** plot_sieves = ['3/4"', '1/2"', '3/8"', '#4', '#8', 'Pan'] (6 จุด)
- **3/8":** plot_sieves = ['1/2"', '3/8"', '#4', '#8', 'Pan'] (5 จุด) — ตัด 3/4" ออกเพราะ Model B ไม่ predict

#### 3. Route และปุ่มใหม่

| Route | Method | ฟังก์ชัน |
|---|---|---|
| `/history/<id>/compare_pdf` | GET | generate_compare_pdf → ส่ง PDF ใน tab ใหม่ |

- ปุ่ม `.btn-compare` (สีเขียว) ท้ายทุก row — active เฉพาะ `has_label=true`, disabled (เทา) ถ้าไม่มี Lab
- JS: `openComparePdf(id)` → `window.open('/history/'+id+'/compare_pdf', '_blank')`

#### 4. Bug Fix: หิน 3/8" ทำให้ Internal Server Error

**Root cause:** `generate_compare_chart` เดิมรับ 7 ค่า แล้วทำ `ai_pass[1:]` → 6 ค่า แต่ `x_labels` 3/8" มีแค่ 5 ตัว → matplotlib crash (array size mismatch)

**Fix:** เปลี่ยนให้รับ `sieve_names` parameter แล้ว build lookup dict เอง → กรอง `plot_sieves` ที่ถูกต้องสำหรับแต่ละ agg_type ทำให้ len(x) = len(ai_y) = len(lab_y) = len(astm_c) เสมอ

**สาเหตุเพิ่มเติม:** `sieve_json` ของ 3/4" มี 7 entries, ของ 3/8" มีแค่ 5 entries — โค้ดเดิมใช้ index-based access ทำให้ misalign — แก้เป็น lookup by sieve name (normalize `No.4→#4`, `No.8→#8`)

#### 5. Layout ปรับให้จบ 1 หน้า A4
- ลด Spacer ทุกจุด (3mm, 2mm, 1.5mm แทน 5mm)
- ตัดส่วนอธิบาย MAE แบบ bullet ออก → เหลือแค่ MAE compact 1 บรรทัด
- Chart: 170×85mm (ลดจาก 90mm)

---

### ไฟล์ที่เปลี่ยน

| ไฟล์ | การเปลี่ยนแปลง |
|---|---|
| `code/app_aggnet_qc.py` | generate_compare_chart(), generate_compare_pdf(), /history/<id>/compare_pdf route, btn-compare + CSS, openComparePdf() JS |

### ปัญหาที่เจอใน Session 10

| ปัญหา | สาเหตุ | วิธีแก้ |
|---|---|---|
| หิน 3/8" → Internal Server Error | array size mismatch ใน matplotlib (6 vs 5) | rewrite generate_compare_chart รับ sieve_names, build lookup dict |
| `git commit` ล้มเหลว | HEAD.lock จาก sandbox | `Remove-Item ".git\HEAD.lock"` ใน PowerShell |

---

## Session 11 — 2026-11-07 to 2026-11-22 (Web App ใช้ไม่ได้ — Debug & Restore)

### ปัญหาที่เจอและวิธีแก้

| ปัญหา | สาเหตุ | วิธีแก้ |
|---|---|---|
| Cloudflare Error 1033 | cloudflared zombie process (Z state) หลัง session reset | ใช้ `os.system("nohup cloudflared tunnel run --token ...")` ใน cell-45 (ที่มี `os` อยู่แล้ว) แทน launch ใน cell ใหม่ |
| Marimo "redefines variables" | `import os` / `import subprocess` ซ้ำกับ cell-45 / cell-0 | ไม่ import ซ้ำ — ใช้ตัวแปรจาก cell เดิมโดยตรง หรือกด "Fix: Wrap in a function" |
| Login ไม่ได้: "ชื่อผู้ใช้หรือรหัสผ่านไม่ถูกต้อง" | **Supabase project ถูก pause** (free tier หยุดเพราะไม่มีกิจกรรม) + `psycopg2` ไม่ได้ติดตั้ง | 1. Resume project ใน Supabase dashboard 2. `pip install psycopg2-binary --break-system-packages` 3. Restart Flask |
| `DB: disabled (No module named 'psycopg2')` | RAILAB session reset → pip packages หายหมด | `pip install psycopg2-binary reportlab Pillow --break-system-packages -q` ทุกครั้งที่ session reset |
| Login ไม่ได้แม้ติดตั้ง psycopg2 แล้ว | Supabase project ยัง pause อยู่ — `DB: disabled (ENOTFOUND tenant/user postgres.ybjmqizmixrqwkgreyer not found)` | กดปุ่ม **"Resume project"** ใน Supabase SQL Editor → รอ 1-2 นาที → Restart Flask |
| password ของ PROS ไม่ทราบ | ไม่เคยบันทึก original password ไว้ | Reset ด้วย `generate_password_hash('pros1234', method='pbkdf2:sha256')` แล้ว UPDATE companies SET password_hash = '...' WHERE username = 'PROS' |
| ลบรายการไม่สำเร็จ ("ลบไม่สำเร็จ") | มี 2 company ใน DB: id=1 (PROS Concrete), id=2 (PROS) — ข้อมูล analyses ทั้งหมดบันทึกใต้ company_id=1 แต่ login เป็น id=2 | Login ด้วย username **"PROS Concrete"** (company_id=1) ซึ่งเป็น account จริง ลบ company id=2 ออก: `DELETE FROM companies WHERE username='PROS' AND id=2` |

### สรุปสถานะหลัง Session 11

- ✅ Supabase resumed — data ครบ (companies + analyses)
- ✅ psycopg2-binary ติดตั้งแล้ว → `DB: Supabase connected`
- ✅ Login ด้วย `PROS Concrete` / `pros1234` ทำงานปกติ
- ✅ ลบ/แก้ไข/PDF ทุกฟีเจอร์ใช้ได้
- ⚠️ **ต้อง pip install + restart Flask ทุกครั้งที่ RAILAB session reset** (packages ไม่ persistent)
- ⚠️ **Supabase free tier หยุดอัตโนมัติ** ถ้าไม่มีการเชื่อมต่อนานพอ — ต้อง Resume ก่อนใช้งาน
