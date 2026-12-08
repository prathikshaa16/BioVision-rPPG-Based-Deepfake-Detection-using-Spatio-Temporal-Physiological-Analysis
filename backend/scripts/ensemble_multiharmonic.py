"""Build a validation-calibrated soft-voting BioVision multi-harmonic ensemble."""

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from backend.app.multimodal_model import BioVisionMultiHarmonic
from backend.scripts.train_advanced_biovision import (
    AugmentedCachedDataset,
    find_optimal_youden_threshold,
)


def build_ensemble(
    checkpoint_paths: Sequence[Path],
    validation_path: Path,
    output_path: Path,
    batch_size: int = 16,
) -> dict:
    if len(checkpoint_paths) < 2:
        raise ValueError('At least two model checkpoints are required for an ensemble')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    validation_dataset = AugmentedCachedDataset(validation_path, is_train=False)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model_states = []
    seeds = []
    probability_runs = []
    labels = None

    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError(f'Checkpoint must be a mapping: {checkpoint_path}')
        architecture = checkpoint.get('architecture')
        if architecture not in (None, 'BioVisionMultiHarmonic'):
            raise ValueError(
                f'Expected BioVisionMultiHarmonic checkpoint, got {architecture!r}: {checkpoint_path}'
            )
        state_dict = checkpoint.get('model_state_dict')
        if not isinstance(state_dict, dict):
            raise ValueError(f'Checkpoint is missing model_state_dict: {checkpoint_path}')

        model = BioVisionMultiHarmonic().to(device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        model_states.append(state_dict)
        seeds.append(checkpoint.get('seed'))

        model_labels = []
        model_probabilities = []
        with torch.inference_mode():
            for visual, rppg, target in validation_loader:
                logits = model(visual.to(device), rppg.to(device))
                model_probabilities.extend(torch.sigmoid(logits).cpu().tolist())
                model_labels.extend(target.tolist())

        current_labels = np.asarray(model_labels, dtype=np.int64)
        if labels is None:
            labels = current_labels
        elif not np.array_equal(labels, current_labels):
            raise RuntimeError('Validation labels changed between ensemble members')
        probability_runs.append(np.asarray(model_probabilities, dtype=np.float64))
        del model

    if labels is None or np.unique(labels).size != 2:
        raise ValueError('Validation data must contain both classes')

    probabilities = np.mean(np.stack(probability_runs), axis=0)
    threshold, metrics = find_optimal_youden_threshold(labels, probabilities)
    ensemble_checkpoint = {
        'architecture': 'BioVisionEnsemble',
        'model_states': model_states,
        'model_architecture': 'BioVisionMultiHarmonic',
        'seeds': seeds,
        'validation_file': str(validation_path.resolve()),
        'optimal_threshold': threshold,
        'best_val_auc': metrics['auc'],
        'metrics_at_optimal_threshold': metrics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ensemble_checkpoint, output_path)
    return ensemble_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description='Build a validation-calibrated multi-harmonic ensemble')
    parser.add_argument(
        '--checkpoint',
        type=Path,
        action='append',
        required=True,
        help='Seed checkpoint; repeat this option for each model',
    )
    parser.add_argument('--val', type=Path, required=True, help='Validation records (.pt)')
    parser.add_argument('--output', type=Path, required=True, help='Ensemble checkpoint (.pt)')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    checkpoint = build_ensemble(args.checkpoint, args.val, args.output, args.batch_size)
    print(
        f"Saved {len(checkpoint['model_states'])}-member ensemble to {args.output} "
        f"(threshold={checkpoint['optimal_threshold']:.4f}, "
        f"validation AUC={checkpoint['best_val_auc']:.4f})"
    )


if __name__ == '__main__':
    main()
