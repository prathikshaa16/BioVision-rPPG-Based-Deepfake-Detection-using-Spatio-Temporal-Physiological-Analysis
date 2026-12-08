"""Extract BioVision multimodal features (32x1792 visual + 240 rPPG) for DFDC.

Extracts:
  - 32 sampled facial crops -> EfficientNet-B4 features [32, 1792]
  - Forehead & cheeks skin ROIs -> CHROM rPPG pulse vector [240]
Saves shard records compatible with BioVision training and evaluation.
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

from backend.app.face_processor import FaceProcessor
from backend.app.rppg import run_rppg_analysis
from backend.app.video_processor import sample_frame_indices, read_frames_by_indices, validate_video


def extract_single_video(video_path: str, fp: FaceProcessor, backbone: torch.nn.Module, device: str = 'cpu', n_frames: int = 32, rppg_size: int = 240, detect_stride: int = 4):
    meta = validate_video(video_path)
    total_frames = meta['frame_count']
    if total_frames < n_frames:
        raise ValueError(f'Video has fewer than {n_frames} frames ({total_frames})')

    indices = sample_frame_indices(total_frames, n_samples=n_frames)
    frames = read_frames_by_indices(video_path, indices)

    sampled_frames = [frame for frame in frames if frame is not None]
    face_crops = []
    for frame, (boxes, _) in zip(sampled_frames, fp.detect_faces_batch(sampled_frames)):
        if boxes:
            face_crops.append(fp.crop_face_box(frame, boxes[0]))

    if not face_crops:
        raise ValueError('NO_FACE_DETECTED')

    weights = EfficientNet_B4_Weights.DEFAULT
    transform = weights.transforms()

    crops_tensor = torch.stack([transform(c) for c in face_crops[:n_frames]])
    if crops_tensor.shape[0] < n_frames:
        pad = n_frames - crops_tensor.shape[0]
        crops_tensor = torch.cat([crops_tensor, crops_tensor[-1:].repeat(pad, 1, 1, 1)], dim=0)

    with torch.inference_mode():
        batch = crops_tensor.to(device)
        feats = backbone.features(batch)
        feats = backbone.avgpool(feats)
        visual_features = torch.flatten(feats, 1).cpu()

    # rPPG extraction
    rppg_data = run_rppg_analysis(video_path, meta, device=device, face_processor=fp, detect_stride=detect_stride)
    signal = rppg_data.get('filtered_signal', {}).get('amplitude') if rppg_data.get('status') == 'AVAILABLE' else None
    if signal is None:
        rppg_vec = np.zeros(rppg_size, dtype=np.float32)
    else:
        sig_arr = np.asarray(signal, dtype=np.float32)
        if sig_arr.size < rppg_size:
            padded = np.zeros(rppg_size, dtype=np.float32)
            padded[:sig_arr.size] = sig_arr
            rppg_vec = padded
        else:
            rppg_vec = sig_arr[:rppg_size]

    return {
        'visual_features': visual_features,
        'rppg': torch.as_tensor(rppg_vec, dtype=torch.float32),
        'rppg_status': rppg_data.get('status', 'UNAVAILABLE'),
        'heart_rate_bpm': rppg_data.get('heart_rate_bpm'),
        'dominant_frequency': rppg_data.get('dominant_frequency'),
        'signal_quality': rppg_data.get('signal_quality'),
    }


def main():
    parser = argparse.ArgumentParser(description='Extract BioVision multimodal features for DFDC')
    parser.add_argument('--manifest', type=Path, required=True, help='Path to jsonl manifest')
    parser.add_argument('--output', type=Path, required=True, help='Output .pt file for extracted records')
    parser.add_argument('--batch-size', type=int, default=32, help='Save interval')
    parser.add_argument('--max-videos', type=int, default=None, help='Limit number of videos (for testing)')
    parser.add_argument('--resume', action='store_true', help='Resume from existing output .pt if present')
    parser.add_argument('--detect-stride', type=int, default=4, help='Run face detector every N frames in rPPG extraction')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    print('Loading EfficientNet-B4 backbone...')
    weights = EfficientNet_B4_Weights.DEFAULT
    backbone = efficientnet_b4(weights=weights).to(device)
    backbone.eval()
    fp = FaceProcessor(device=device)

    records = []
    with open(args.manifest, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if args.max_videos:
        records = records[:args.max_videos]

    print(f'Processing {len(records)} videos from manifest: {args.manifest}')

    results = []
    failed = []
    seen = set()
    if args.resume and args.output.exists():
        existing = torch.load(args.output, map_location='cpu', weights_only=False)
        results = list(existing.get('records', []))
        failed = list(existing.get('failed', []))
        seen = {r.get('video') for r in results} | {f.get('video') for f in failed}
        print(f'Resuming from {args.output}: {len(results)} usable, {len(failed)} failed already saved.')

    start_time = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for idx, rec in enumerate(records):
        video_path = rec['video']
        if video_path in seen:
            continue
        try:
            feats = extract_single_video(video_path, fp, backbone, device=device, detect_stride=args.detect_stride)
            item = dict(rec)
            item.update(feats)
            results.append(item)
        except Exception as e:
            failed.append({'video': video_path, 'error': str(e)})
            print(f'[{idx + 1}/{len(records)}] Failed: {Path(video_path).name} -> {e}')
        if (idx + 1) % 10 == 0 or idx == len(records) - 1:
            elapsed = max(time.time() - start_time, 1e-3)
            rate = (idx + 1) / elapsed
            eta_min = ((len(records) - idx - 1) / max(rate, 1e-6)) / 60.0
            print(f'[{idx + 1}/{len(records)}] Success={len(results)} Fail={len(failed)} ({rate:.2f} vid/s, ETA={eta_min:.1f}m)')
        if args.batch_size > 0 and (idx + 1) % args.batch_size == 0:
            torch.save({
                'records': results,
                'failed': failed,
                'total_manifest': len(records),
                'usable': len(results),
                'failed_count': len(failed),
                'elapsed_seconds': round(time.time() - start_time, 2),
            }, args.output)
    payload = {
        'records': results,
        'failed': failed,
        'total_manifest': len(records),
        'usable': len(results),
        'failed_count': len(failed),
        'elapsed_seconds': round(time.time() - start_time, 2),
    }

    torch.save(payload, args.output)
    print(f'[OK] Saved {len(results)} records to {args.output} (Failed: {len(failed)}) in {payload["elapsed_seconds"]}s')


if __name__ == '__main__':
    main()
