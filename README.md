# EcoHazNet

**Medical-Waste Instance Segmentation with Hazard Assessment and Environmental Recommendation System**

EcoHazNet uses a YOLOv8n-seg model to detect and segment medical-waste items, then applies a separate, rule-based pipeline to interpret what was found: WHO hazard categories, spatial relationships, contamination, scene risk, prediction stability, carbon estimates, and circular-economy recommendations. Results are shown in a live dashboard and exported as reports.

The learned model and the downstream rules are deliberately kept separate, so you can inspect where each output comes from.

---

## Highlights

- **Instance segmentation** of 38 medical-waste classes with YOLOv8n-seg
- **Hazard assessment** via a WHO-based hazard knowledge base (rule-based)
- **Scene analysis**: spatial scene graph, contamination propagation, scene-level risk scoring
- **Trust analysis**: repeated inference with Test-Time Augmentation (or MC Dropout) for per-object uncertainty and trust indicators
- **Environmental analysis**: carbon footprint and avoided-emissions estimates from a Medical Waste Knowledge Base (MWKB)
- **Decision support**: reuse / recycle / energy recovery / safe disposal recommendations using the waste hierarchy
- **Real-time mode**: webcam or video input with a live OpenCV dashboard and per-session summaries

---

## Results

Held-out **test split** (1,445 images), final checkpoint (epoch 100):

| Task | Precision | Recall | mAP@50 | mAP@50-95 |
|------|-----------|--------|--------|-----------|
| Bounding box | 0.961 | 0.925 | 0.945 | 0.824 |
| Segmentation mask | 0.942 | 0.906 | 0.917 | 0.710 |

Validation split (2,889 images): mask mAP@50-95 = 0.677, box mAP@50-95 = 0.797.

Measured per-image speed on the test run: about 0.9 ms preprocess, 1.5 ms inference, 0.9 ms postprocess.

> **Important caveat.** The accompanying paper reports that an audit found some source groups shared between the train, validation, and test partitions. These scores therefore describe this development split and do **not** establish generalization to independently collected images. The hazard rules and mass-based environmental calculations have also not been independently validated; treat their outputs as scenario estimates. See `Document/Research Paper.pdf` for details.

---

## Dataset

- **Source:** assembled from several Roboflow-style YOLOv8 exports (MedBin variants and additional sets), merged and harmonized to 38 classes. Download link is in `Dataset/Link.txt` (Kaggle: `aksh0322/dataset`).
- **Size:** 14,445 images, 38 classes

| Split | Images |
|-------|--------|
| Train | 10,111 |
| Validation | 2,889 |
| Test | 1,445 |

Expected layout (YOLO segmentation format):

```
<dataset_root>/
├── train/images  train/labels
├── valid/images  valid/labels
└── test/images   test/labels
```

`Code/Data_merge_code/` contains the scripts used to build the merged dataset (class inspection, renaming and merging, duplicate removal, class remapping, balanced split, visual check). They contain hardcoded local Windows paths, so edit `BASE_PATH` / `OUTPUT_PATH` before running.

**Classes (38):** bloody_objects, mask, n95, oxygen_cylinder, radioactive_objects, bandage, blade, capsule, cotton_swab, covid_buffer, covid_buffer_box, covid_test_case, gauze, glass_bottle, harris_uni_core, harris_uni_core_cap, iodine_swab, mercury_thermometer, paperbox, pill, plastic_medical_bag, plastic_medical_bottle, medical_gloves, reagent_tube, reagent_tube_cap, scalpel, single_channel_pipette, syringe, transferpettor_glass, transferpettor_plastic, tweezer_metal, tweezer_plastic, unguent, electronic_thermometer, cap_plastic, drug_packaging, medical_infusion_bag, needle.

---

## Pipeline

The code is organized as phases. Each phase consumes the standardized output of the previous one.

| Phase | Module | Purpose |
|-------|--------|---------|
| 1 | `dataset_verification.py` | Read-only dataset discovery and verification |
| 2 | `training_engine.py` | Training, bounded hyperparameter tuning, validation, held-out testing |
| 2A | `perception_engine.py` | YOLO segmentation inference, preprocessing, standardized detection output |
| 2B | `hazard_prediction.py` | WHO hazard knowledge base mapping all 38 classes to hazard category and severity |
| 2C | `prediction_output_pipeline.py` | Flat per-image records, spatial metadata, run summaries, CSV export |
| 3A | `spatial_relationship_analysis.py` | Distances, IoU overlap, neighborhoods, spatial scene graph |
| 3B | `contamination_modeling.py` | Contamination propagation, hotspots, segregation-breach flags |
| 3C | `scene_risk_assessment.py` | Scene-level risk score (Low / Medium / High / Critical) |
| 4 | `uncertainty_analysis.py` | TTA / MC Dropout uncertainty, uncertainty map, trust indicators, calibration metrics |
| 5 | `carbon_intelligence.py` | MWKB loading and validation, carbon footprint and avoided emissions |
| 6 | `circular_economy_decision.py` | Reuse / recycling / energy recovery / disposal recommendation and sustainability score |
| 7 | `dashboard_deployment.py` | Analytics, executive reports, CSV ledger, deployment entry point |
| RT | `realtime_inference.py`, `realtime_dashboard.py`, `session_summary.py` | Webcam/video orchestration, live OpenCV dashboard, session analytics |

Design notes:

- Hazard, contamination, and risk logic is **rule-based**. The dataset has no hazard or contamination ground truth, so no supervised classifier is trained for these stages.
- MC Dropout needs `Dropout` layers, which standard YOLOv8-seg lacks. Test-Time Augmentation is the default and always works.
- Calibration metrics (ECE, Brier score, NLL) are implemented but only computed when correctness labels are supplied.
- Carbon values in session summaries are repeated per-evaluation scene estimates, not cumulative physical totals, because there is no cross-frame object tracker.

---

## Repository Structure

```
EcoHazNet/
├── Code/
│   ├── Data_merge_code/        # Dataset assembly scripts (part1 to part6)
│   ├── dataset_verification.py
│   ├── training_engine.py
│   ├── perception_engine.py
│   ├── hazard_prediction.py
│   ├── prediction_output_pipeline.py
│   ├── spatial_relationship_analysis.py
│   ├── contamination_modeling.py
│   ├── scene_risk_assessment.py
│   ├── uncertainty_analysis.py
│   ├── carbon_intelligence.py
│   ├── circular_economy_decision.py
│   ├── dashboard_deployment.py
│   ├── realtime_inference.py
│   ├── realtime_dashboard.py
│   └── session_summary.py
├── Dataset/
│   └── Link.txt                # Kaggle dataset link
├── Document/
│   ├── Report.pdf              # Full project report
│   └── Research Paper.pdf
├── models/
│   └── yolov8n-seg.zip         # Pretrained base weights
└── runs/
    ├── training/               # Curves, confusion matrices, metrics, configs
    │   ├── Models.zip          # best.pt, framework_best.pt, last.pt
    │   └── tuning/tuning.zip   # Hyperparameter trial runs
    └── sessions/               # Example real-time session outputs
```

---

## Setup

Python 3.10 was used (per the bundled bytecode). There is no `requirements.txt` in the archive; based on the imports, you will need roughly:

```bash
pip install ultralytics torch opencv-python numpy pillow pyyaml tqdm rich
```

The carbon and decision phases also read the MWKB spreadsheet, which needs a reader such as `pandas` and `openpyxl`. A GPU is strongly recommended for training.

**Before using the models**, unzip the bundled archives:

```bash
unzip models/yolov8n-seg.zip -d models/
unzip runs/training/Models.zip -d runs/training/
```

---

## Usage

All commands are run from the `Code/` directory, since the modules import each other.

### Train

```bash
python training_engine.py --dataset /path/to/dataset
```

Useful options: `--epochs`, `--batch`, `--imgsz`, `--device`, `--tune` (with `--trials`, `--tune-epochs`), `--selection-metric`, `--patience`, `--resume`. The recorded run used 100 epochs, batch 8, image size 640, SGD with tuned hyperparameters (about 6.4 hours of training).

### Run on an image or folder

```bash
python dashboard_deployment.py --image path/to/image.jpg --weights path/to/best.pt --mwkb-path path/to/MWKB.xlsx
python dashboard_deployment.py --folder path/to/images/ --weights path/to/best.pt --output-dir ecohaznet_outputs
```

### Real-time webcam or video

```bash
python dashboard_deployment.py --webcam 0 --weights path/to/best.pt
python dashboard_deployment.py --video path/to/clip.mp4 --weights path/to/best.pt
```

Options include `--device {auto,cuda,mps,cpu}`, `--uncertainty-every`, `--environment-every`, `--decision-every` (frame intervals for the heavier phases), `--uncertainty-passes`, and `--snapshot-dir`.

### Outputs

- Per-image executive reports (`executive_report_<name>.txt`) and a master CSV ledger in `--output-dir`
- Session folders under `runs/sessions/<id>/` containing `session_metrics.csv`, `session_summary.json`, and `session_summary.png`

Each phase module also has its own `main()` for standalone demonstration.

---

## Known Limitations

- Source-group overlap between partitions inflates the reported metrics (see the caveat above).
- Hazard categories, contamination rules, and environmental factors are configured assumptions, not validated measurements.
- The MWKB spreadsheet is required for Phases 5 to 7 and is not included in this archive; place it alongside the dataset's `master_data.yaml` or pass `--mwkb-path`.
- Several scripts contain hardcoded local paths and need adjusting for your machine.

---

## Documentation

- `Document/Research Paper.pdf`: concise paper describing the method, dataset audit, and results
- `Document/Report.pdf`: full project report

## Authors

Daksh Soni, Priyanshu Nayak, Sanika Khandelwal, and Gaurav Paliwal. SVKM's NMIMS, Indore Campus.

Faculty mentor: Dr. Gaurav Paliwal, School of Technology Management & Engineering (STME).

## Acknowledgements

Built on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). Dataset lineage includes MedBin (Xu et al.). Hazard categories follow WHO healthcare-waste guidance.

## License

No license file was included in the archive. Add one (for example MIT) before publishing.
