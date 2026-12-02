# 🐾 SafePaws — Stray Dog Detection & Aggression Alert System

SafePaws watches street-camera video, **detects and tracks stray dogs**, **classifies whether each dog is calm or aggressive (barking)**, and **flags threats to nearby people** such as an aggressive dog close to a person, a fast-approaching dog or a pack forming.

## Pipeline

```
Video frame
   │
   ├─► YOLOv8n (COCO)              → people boxes
   ├─► YOLOv8n (fine-tuned) + ByteTrack → dog boxes + track IDs
   │        │
   │        └─► crop dog (upper 60% of box) → ResNet50V2 classifier → CALM / AGGRESSIVE
   │
   └─► Threat rules
         • aggressive dog within DANGER_DISTANCE of a person
         • dog speed (px/frame, from track history) > RUNNING_THRESHOLD
         • two or more dogs within PACK_DISTANCE → pack alert
   → annotated output video
```

## Results

**Dog/person detector: YOLOv8n fine-tuned for 50 epochs at 640 px** (Roboflow *Stray Dogs* dataset; 687 validation images)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| dog | 0.69 | 0.77 | **0.69** | 0.43 |
| person | 0.63 | 0.48 | 0.59 | 0.42 |
| all | 0.66 | 0.63 | 0.64 | 0.42 |

Inference takes about 2.2 ms per image on a Colab T4.

**Behaviour classifier: calm vs barking/aggressive** (2,747 images, 80/20 split)

| Model | Final val accuracy | Notes |
|---|---|---|
| EfficientNetB0 (fine-tuned last 100 layers) | ~57–72% (unstable) | collapsed toward the majority class |
| **ResNet50V2 + class weights** | **~93–95%** | balanced class weights (1.84 / 0.69) for a 2.7:1 imbalance |

## Key design decisions

- **Two detectors instead of one.** The fine-tuned model handles dogs. The stock COCO YOLOv8n handles people, because the dataset's person labels are sparse (recall 0.48).
- **ResNet50V2 over EfficientNetB0.** EfficientNet's validation accuracy oscillated and favoured the majority "calm" class. ResNet50V2 with class-weighted loss trained stably.
- **Head crop.** The classifier sees only the upper 60% of each dog box, so it focuses on the head and mouth, where barking and bared teeth show.
- **Tracking for motion.** ByteTrack IDs (through `model.track`) let us compute per-dog speed between frames, which feeds the "running" alert.

## Limitations and next steps

- The train/val split is a random `validation_split`. Near-duplicate frames from the same video can land in both sets, so validation accuracy is probably optimistic. **Next:** split by video source.
- The train/val accuracy gap (99.6% vs 93%) shows some overfitting. **Next:** stronger augmentation and a held-out test set.
- Distance thresholds are in pixels, so they depend on the camera. **Next:** camera calibration or a homography to get metres.
- The risk-forecasting LSTM and heatmap (sections 9–10 of the notebook) use **synthetic data** and are a proof of concept only.
- **Next:** export to ONNX/TensorRT and benchmark speed and accuracy on edge hardware.

## Run it

1. Open `SafePaws.ipynb` in Google Colab with a GPU runtime.
2. Add a Colab secret or environment variable named `ROBOFLOW_API_KEY`.
3. Run the cells in order: setup → dataset → YOLO training → behaviour classifier → video pipeline.

```bash
pip install -r requirements.txt
```

## Tech stack

Python · PyTorch (Ultralytics YOLOv8) · TensorFlow/Keras · OpenCV · NumPy · pandas · scikit-learn · Folium · Roboflow
