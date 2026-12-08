"""Regression tests for rPPG temporal padding invariance in multimodal BioVision models."""

from pathlib import Path
import unittest

import torch

from backend.app.face_processor import FaceProcessor
from backend.app.multimodal_model import (
    BioVisionMultimodalModel,
    BioVisionVisualRppgModel,
)
from backend.scripts.train_multimodal import (
    build_balanced_sampler,
    build_optimizer_param_groups,
    collate,
    compute_class_stats,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
UNIFIED_CKPT = REPO_ROOT / 'backend' / 'models' / 'biovision_unified_648_seed42.pt'


class TestMultimodalPaddingInvariance(unittest.TestCase):
    """Verify masked rPPG pooling eliminates mini-batch zero-padding drift."""

    def test_unified_checkpoint_padding_invariance(self):
        self.assertTrue(UNIFIED_CKPT.exists(), f'Missing unified checkpoint: {UNIFIED_CKPT}')
        state = torch.load(UNIFIED_CKPT, map_location='cpu', weights_only=False)
        state_dict = state.get('model_state_dict', state) if isinstance(state, dict) else state

        model = BioVisionMultimodalModel()
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        torch.manual_seed(1234)
        short_item = {
            'visual': torch.randn(16, 3, 224, 224),
            'rppg': torch.randn(150),
            'mfcc': torch.randn(16, 40),
            'mouth': torch.randn(16, 40),
            'length': torch.tensor(16, dtype=torch.long),
            'label': torch.tensor(0.0),
        }
        long_item = {
            'visual': torch.randn(32, 3, 224, 224),
            'rppg': torch.randn(240),
            'mfcc': torch.randn(32, 40),
            'mouth': torch.randn(32, 40),
            'length': torch.tensor(32, dtype=torch.long),
            'label': torch.tensor(1.0),
        }

        single_batch = collate([short_item], include_audio_lip=True)
        paired_batch = collate([short_item, long_item], include_audio_lip=True)

        with torch.no_grad():
            single_inputs = {k: v for k, v in single_batch.items() if k != 'labels'}
            paired_inputs = {k: v for k, v in paired_batch.items() if k != 'labels'}
            single_prob = torch.sigmoid(model(**single_inputs))[0].item()
            paired_prob = torch.sigmoid(model(**paired_inputs))[0].item()

        self.assertAlmostEqual(single_prob, paired_prob, places=5)

    def test_visual_rppg_padding_invariance_and_legacy_call(self):
        model = BioVisionVisualRppgModel()
        model.eval()

        torch.manual_seed(5678)
        short_item = {
            'visual': torch.randn(12, 3, 224, 224),
            'rppg': torch.randn(90),
            'length': torch.tensor(12, dtype=torch.long),
            'label': torch.tensor(1.0),
        }
        long_item = {
            'visual': torch.randn(24, 3, 224, 224),
            'rppg': torch.randn(240),
            'length': torch.tensor(24, dtype=torch.long),
            'label': torch.tensor(0.0),
        }

        single_batch = collate([short_item], include_audio_lip=False)
        paired_batch = collate([short_item, long_item], include_audio_lip=False)

        with torch.no_grad():
            single_inputs = {k: v for k, v in single_batch.items() if k != 'labels'}
            paired_inputs = {k: v for k, v in paired_batch.items() if k != 'labels'}
            single_logit = model(**single_inputs)[0].item()
            paired_logit = model(**paired_inputs)[0].item()
            legacy_logit = model(
                single_batch['visual'],
                single_batch['rppg'],
                single_batch['lengths'],
            )[0].item()

        self.assertAlmostEqual(single_logit, paired_logit, places=5)
        self.assertAlmostEqual(single_logit, legacy_logit, places=5)

    def test_training_balance_differential_lr_and_crop_helper(self):
        import numpy as np

        records = [{'label': 1}] * 8 + [{'label': 0}] * 2
        pos_weight, focal_alpha = compute_class_stats(records)
        self.assertAlmostEqual(pos_weight, 0.25, places=6)
        self.assertAlmostEqual(focal_alpha, 0.20, places=6)

        sampler = build_balanced_sampler(records)
        self.assertIsNotNone(sampler)
        weights = sampler.weights.numpy()
        self.assertAlmostEqual(float(weights[0] * 8), float(weights[-1] * 2), places=5)

        model = BioVisionVisualRppgModel(pretrained_backbone=False)
        groups = build_optimizer_param_groups(model, base_lr=1e-4, backbone_lr_scale=0.2)
        self.assertEqual(len(groups), 2)
        self.assertAlmostEqual(groups[0]['lr'], 2e-5, places=8)
        self.assertAlmostEqual(groups[1]['lr'], 1e-4, places=8)

        fp = FaceProcessor(device='cpu')
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        crop = fp.crop_face_box(frame, (50, 50, 150, 150))
        self.assertEqual(crop.size, (224, 224))


if __name__ == '__main__':
    unittest.main()
