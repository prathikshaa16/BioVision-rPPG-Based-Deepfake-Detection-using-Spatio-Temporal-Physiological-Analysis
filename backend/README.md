# Deepfake Detector — Backend

FastAPI scaffold. Run:

```
cd backend
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Disk-bounded visual+rPPG training

For audio-free datasets such as the repository's Celeb-DF v2 and Google/Jigsaw
DFD manifests, extract face crops as JPEG sequences and train the visual+rPPG
model end to end. JPEG crops are decoded and ImageNet-normalized by the training
dataset; `.npy` remains available for existing feature manifests.

Run these commands from the repository root, replacing `data/dfdc` with
`data/celebdf` for Celeb-DF:

```
python -m backend.scripts.extract_multimodal_features --manifest-dir data/dfdc --output-dir data/features/dfdc --split train --mode visual-rppg --visual-format jpeg --resume --face-landmarker-model backend/models/face_landmarker.task
python -m backend.scripts.extract_multimodal_features --manifest-dir data/dfdc --output-dir data/features/dfdc --split val --mode visual-rppg --visual-format jpeg --resume --face-landmarker-model backend/models/face_landmarker.task
python -m backend.scripts.train_multimodal --train-manifest data/features/dfdc/train.jsonl --val-manifest data/features/dfdc/val.jsonl --mode visual-rppg --pretrained-backbone --balanced-sampler --backbone-lr-scale 0.2 --amp --batch-size 1
```

The extractor uses MTCNN when `facenet-pytorch` is installed and otherwise
falls back to OpenCV Haar detection. Record the detector used with any reported
benchmark. JPEG mode still requires enough RAM/VRAM for the selected training
batch; lower `--batch-size` if needed.

## Cached-feature model training

The cached-feature trainer supports both the quality-gated and multi-harmonic
architectures. Each checkpoint includes its architecture name, seed, and
validation-calibrated threshold, so the evaluator's
`--use-checkpoint-threshold` option can load it without manually selecting the
model kind.

Train the three multi-harmonic seeds independently, using distinct checkpoint
paths. Then create a soft-voting ensemble whose threshold is calibrated only
on the validation split:

```
python -m backend.scripts.train_advanced_biovision --train data/cache/unified_train.pt --val data/cache/unified_val.pt --model-kind multi-harmonic --seed 42 --output backend/models/biovision_multiharmonic_seed42.pt
python -m backend.scripts.train_advanced_biovision --train data/cache/unified_train.pt --val data/cache/unified_val.pt --model-kind multi-harmonic --seed 101 --output backend/models/biovision_multiharmonic_seed101.pt
python -m backend.scripts.train_advanced_biovision --train data/cache/unified_train.pt --val data/cache/unified_val.pt --model-kind multi-harmonic --seed 777 --output backend/models/biovision_multiharmonic_seed777.pt
python -m backend.scripts.ensemble_multiharmonic --checkpoint backend/models/biovision_multiharmonic_seed42.pt --checkpoint backend/models/biovision_multiharmonic_seed101.pt --checkpoint backend/models/biovision_multiharmonic_seed777.pt --val data/cache/unified_val.pt --output backend/models/biovision_multiharmonic_ensemble.pt
```
