"""Evaluate a trained BioVision checkpoint on a held-out feature manifest.

Supports both the legacy JSONL manifests and Kaggle-style cached .pt record files.
"""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from backend.scripts.train_multimodal import FeatureManifest, collate
from backend.scripts.train_advanced_biovision import QualityGatedFusionModel
from backend.app.multimodal_model import (
    BioVisionEnsemble,
    BioVisionMultiHarmonic,
    build_biovision_multimodal_model,
    build_biovision_visual_rppg_model,
)


class CachedFeatureManifest(Dataset):
    """Load precomputed [T,1792] visual embeddings and rPPG records."""

    def __init__(self, path: str):
        self.path = Path(path).resolve()
        payload = torch.load(self.path, map_location='cpu', weights_only=False)
        if isinstance(payload, dict) and isinstance(payload.get('records'), list):
            self.records = payload['records']
        elif isinstance(payload, list):
            self.records = payload
        else:
            raise ValueError(f'Expected a .pt file containing records: {self.path}')
        if not self.records:
            raise ValueError(f'No cached evaluation records found in {self.path}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        visual = record.get('visual_features', record.get('visual'))
        rppg = record.get('rppg')
        label = record.get('label', record.get('y'))
        if visual is None or rppg is None or label is None:
            raise ValueError(f'Cached record {index} is missing visual, rPPG, or label data')
        visual = torch.as_tensor(visual, dtype=torch.float32)
        rppg = torch.as_tensor(rppg, dtype=torch.float32).flatten()
        if visual.ndim != 2 or visual.shape[1] != 1792:
            raise ValueError(f'Cached record {index} visual shape must be [T,1792], got {tuple(visual.shape)}')
        if visual.shape[0] != 32 or rppg.numel() != 240:
            raise ValueError(
                f'Cached record {index} must have [32,1792] visual and [240] rPPG, '
                f'got {tuple(visual.shape)} and {tuple(rppg.shape)}'
            )
        return {
            'visual_features': visual,
            'rppg': rppg,
            'labels': torch.tensor(float(label), dtype=torch.float32),
        }


def infer_model_kind(checkpoint, requested: str) -> str:
    if requested != 'auto':
        return requested
    architecture = checkpoint.get('architecture', '') if isinstance(checkpoint, dict) else ''
    if isinstance(checkpoint, dict) and 'model_states' in checkpoint or architecture == 'BioVisionEnsemble':
        return 'ensemble'
    if architecture == 'BioVisionMultiHarmonic':
        return 'multi-harmonic'
    if architecture == 'QualityGatedFusionModel':
        return 'quality-gated'
    state_dict = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if any(key.startswith('vis_proj.') for key in state_dict):
        return 'multi-harmonic'
    if 'gate.0.weight' in state_dict and 'visual_lstm.weight_ih_l0' in state_dict:
        return 'quality-gated'
    return 'raw'


def load_evaluation_model(checkpoint, model_kind: str, mode: str):
    state_dict = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if model_kind == 'ensemble':
        model_states = checkpoint.get('model_states') if isinstance(checkpoint, dict) else None
        if not model_states:
            raise ValueError('Ensemble checkpoint is missing model_states')
        sub_models = []
        for sub_state in model_states:
            sub_model = BioVisionMultiHarmonic()
            sub_model.load_state_dict(sub_state, strict=True)
            sub_models.append(sub_model)
        return BioVisionEnsemble(sub_models)
    if model_kind == 'multi-harmonic':
        model = BioVisionMultiHarmonic()
    elif model_kind == 'quality-gated':
        model = QualityGatedFusionModel()
    elif model_kind == 'raw':
        model = build_biovision_multimodal_model() if mode == 'full' else build_biovision_visual_rppg_model()
    else:
        raise ValueError(f'Unsupported evaluation model kind: {model_kind}')
    model.load_state_dict(state_dict, strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(description='Evaluate BioVision multimodal checkpoint')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--mode', choices=('full', 'visual-rppg'), default='visual-rppg')
    parser.add_argument(
        '--model-kind',
        choices=('auto', 'raw', 'quality-gated', 'multi-harmonic', 'ensemble'),
        default='auto',
    )
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--use-checkpoint-threshold', action='store_true', help='Use best_threshold saved inside checkpoint metadata if present')
    parser.add_argument('--output-dir', default=None, help='Directory for metrics, ROC, confusion matrix, and predictions')
    args = parser.parse_args()

    if args.batch_size != 1:
        parser.error('Evaluation requires --batch-size 1 to avoid padding or cohort-dependent predictions')

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model_kind = infer_model_kind(checkpoint, args.model_kind)
    cached_model = model_kind in {'quality-gated', 'multi-harmonic', 'ensemble'}
    include_audio_lip = args.mode == 'full'
    dataset = (
        CachedFeatureManifest(args.manifest)
        if cached_model
        else FeatureManifest(args.manifest, include_audio_lip)
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=(None if cached_model else lambda batch: collate(batch, include_audio_lip)),
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_evaluation_model(checkpoint, model_kind, args.mode).to(device)
    model.eval()
    threshold_keys = ('best_threshold', 'optimal_threshold', 'selected_threshold', 'threshold')
    checkpoint_threshold = next(
        (checkpoint[key] for key in threshold_keys if isinstance(checkpoint, dict) and key in checkpoint),
        args.threshold,
    )
    eval_threshold = float(checkpoint_threshold) if args.use_checkpoint_threshold else args.threshold

    probabilities = []
    labels = []
    source_videos = []
    with torch.inference_mode():
        for batch in loader:
            if cached_model:
                visual = batch['visual_features'].to(device)
                rppg = batch['rppg'].to(device)
                outputs = model(visual, rppg)
            else:
                inputs = {key: value.to(device) for key, value in batch.items() if key != 'labels'}
                outputs = model(**inputs)
            probabilities.extend(torch.sigmoid(outputs).cpu().tolist())
            labels.extend(batch['labels'].tolist())
            source_videos.extend(batch.get('source_video', [''] if cached_model else []))

    predictions = [int(probability >= eval_threshold) for probability in probabilities]
    tp = sum(pred == 1 and label == 1 for pred, label in zip(predictions, labels))
    tn = sum(pred == 0 and label == 0 for pred, label in zip(predictions, labels))
    fp = sum(pred == 1 and label == 0 for pred, label in zip(predictions, labels))
    fn = sum(pred == 0 and label == 1 for pred, label in zip(predictions, labels))
    total = len(labels)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    balanced_accuracy = balanced_accuracy_score(labels, predictions) if len(set(labels)) > 1 else 0.0
    roc_auc = roc_auc_score(labels, probabilities) if len(set(labels)) > 1 else None
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).resolve().parent / 'evaluation'
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'predictions.csv').open('w', encoding='utf-8') as stream:
        stream.write('index,source_video,label,probability,prediction\n')
        for index, (label, probability, prediction) in enumerate(zip(labels, probabilities, predictions)):
            record = dataset.records[index] if index < len(dataset.records) and isinstance(dataset.records[index], dict) else {}
            source_video_fallback = source_videos[index] if index < len(source_videos) else ''
            source_video = str(
                record.get('source_video')
                or record.get('relative_video')
                or record.get('video')
                or source_video_fallback
                or ''
            ).replace(',', ';')
            stream.write(f'{index},{source_video},{int(label)},{probability:.8f},{prediction}\n')
    if roc_auc is not None:
        false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, probabilities)
        with (output_dir / 'roc.csv').open('w', encoding='utf-8') as stream:
            stream.write('false_positive_rate,true_positive_rate,threshold\n')
            for fpr, tpr, threshold in zip(false_positive_rate, true_positive_rate, thresholds):
                stream.write(f'{fpr:.8f},{tpr:.8f},{threshold:.8f}\n')
    with (output_dir / 'confusion_matrix.csv').open('w', encoding='utf-8') as stream:
        stream.write('actual,predicted,count\n0,0,%d\n0,1,%d\n1,0,%d\n1,1,%d\n' % (tn, fp, fn, tp))
    report = {
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'manifest': str(Path(args.manifest).resolve()),
        'mode': args.mode,
        'model_kind': model_kind,
        'threshold': eval_threshold,
        'samples': total,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'accuracy': round(accuracy, 6),
        'precision': round(precision, 6),
        'recall': round(recall, 6),
        'f1': round(f1, 6),
        'specificity': round(specificity, 6),
        'balanced_accuracy': round(balanced_accuracy, 6),
        'roc_auc': round(roc_auc, 6) if roc_auc is not None else None,
        'predictions_file': str((output_dir / 'predictions.csv').resolve()),
        'roc_file': str((output_dir / 'roc.csv').resolve()) if roc_auc is not None else None,
        'confusion_matrix_file': str((output_dir / 'confusion_matrix.csv').resolve()),
    }
    (output_dir / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()