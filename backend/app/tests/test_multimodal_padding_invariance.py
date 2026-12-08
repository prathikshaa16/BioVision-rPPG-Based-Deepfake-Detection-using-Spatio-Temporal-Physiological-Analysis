"""Regression tests for rPPG temporal padding invariance in multimodal BioVision models."""

from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from backend.app.face_processor import FaceProcessor
from backend.app.multimodal_model import (
    BioVisionEnsemble,
    BioVisionMultiHarmonic,
    BioVisionMultimodalModel,
    BioVisionVisualRppgModel,
)
from backend.scripts.ensemble_multiharmonic import build_ensemble
from backend.scripts.train_advanced_biovision import (
    QualityGatedFusionModel,
    build_training_model,
)
from backend.scripts.train_multimodal import (
    build_balanced_sampler,
    build_optimizer_param_groups,
    collate,
    compute_class_stats,
    FeatureManifest,
)
from backend.scripts.evaluate_multimodal import (
    CachedFeatureManifest,
    infer_model_kind,
    load_evaluation_model,
)
from backend.scripts.extract_multimodal_features import extract_record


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

    def test_feature_manifest_loads_and_normalizes_jpeg_frame_sequences(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            frames_dir = root / 'clip_frames'
            frames_dir.mkdir()
            pixels = np.full((224, 224, 3), (120, 64, 200), dtype=np.uint8)
            for index in range(2):
                Image.fromarray(pixels).save(frames_dir / f'frame_{index:03d}.jpg', quality=95)
            rppg_path = root / 'clip_rppg.npy'
            np.save(rppg_path, np.linspace(-1, 1, 30, dtype=np.float32))
            manifest_path = root / 'train.jsonl'
            manifest_path.write_text(json.dumps({
                'visual': str(frames_dir),
                'rppg': str(rppg_path),
                'label': 1,
            }) + '\n', encoding='utf-8')

            sample = FeatureManifest(str(manifest_path), include_audio_lip=False)[0]

        self.assertEqual(tuple(sample['visual'].shape), (2, 3, 224, 224))
        self.assertEqual(tuple(sample['rppg'].shape), (30,))
        self.assertEqual(sample['length'].item(), 2)
        self.assertTrue(torch.isfinite(sample['visual']).all())
        self.assertAlmostEqual(sample['visual'][0, 0, 112, 112].item(), (120 / 255 - 0.485) / 0.229, delta=0.1)

    def test_feature_extractor_writes_jpeg_frame_sequence(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            face_processor = Mock()
            face_processor.detect_faces.return_value = ([(10, 10, 100, 100)], None)
            face_processor.crop_face_box.return_value = Image.new('RGB', (224, 224), (100, 150, 200))
            frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(32)]
            rppg_result = {
                'status': 'AVAILABLE',
                'filtered_signal': {'amplitude': np.linspace(-1, 1, 240, dtype=np.float32)},
            }
            with patch('backend.scripts.extract_multimodal_features.validate_video', return_value={'frame_count': 32}), \
                 patch('backend.scripts.extract_multimodal_features.sample_frame_indices', return_value=list(range(32))), \
                 patch('backend.scripts.extract_multimodal_features.read_frames_by_indices', return_value=frames), \
                 patch('backend.scripts.extract_multimodal_features.run_rppg_analysis', return_value=rppg_result):
                record = extract_record(
                    {
                        'video': 'sample.mp4',
                        'relative_video': 'sample.mp4',
                        'label': 1,
                    },
                    root,
                    face_processor,
                    'cpu',
                    root / 'unused.task',
                    'visual-rppg',
                    visual_format='jpeg',
                )

            frame_paths = list(Path(record['visual']).glob('frame_*.jpg'))
            self.assertEqual(len(frame_paths), 32)
            self.assertTrue(Path(record['rppg']).is_file())
            manifest_path = root / 'train.jsonl'
            manifest_path.write_text(json.dumps(record) + '\n', encoding='utf-8')
            self.assertEqual(tuple(FeatureManifest(str(manifest_path), include_audio_lip=False)[0]['visual'].shape), (32, 3, 224, 224))

    def test_face_detector_minimum_size_scales_with_detection_image(self):
        fp = FaceProcessor(device='cpu')
        fp._use_mtcnn = False
        fp.detector = Mock()
        fp.detector.detectMultiScale.return_value = np.asarray([[10, 20, 30, 40]])

        boxes, _ = fp.detect_faces(np.zeros((1080, 1920, 3), dtype=np.uint8))

        self.assertEqual(fp.detector.detectMultiScale.call_args.kwargs['minSize'], (10, 10))
        self.assertEqual(boxes, [(30, 60, 120, 180)])

    def test_mtcnn_batch_detection_preserves_original_frame_coordinates(self):
        fp = FaceProcessor(device='cpu')
        fp._use_mtcnn = True
        fp.detector = Mock()
        fp.detector.detect.return_value = (
            [
                np.asarray([[10.0, 20.0, 40.0, 60.0]]),
                np.asarray([[10.0, 20.0, 40.0, 60.0]]),
            ],
            [np.asarray([0.9]), np.asarray([0.8])],
        )
        frames = [
            np.zeros((1080, 1920, 3), dtype=np.uint8),
            np.zeros((720, 1280, 3), dtype=np.uint8),
        ]

        detections = fp.detect_faces_batch(frames)

        self.assertEqual(len(fp.detector.detect.call_args.args[0]), 2)
        self.assertEqual([image.size for image in fp.detector.detect.call_args.args[0]], [(640, 360), (640, 360)])
        self.assertEqual(detections[0], ([(30, 60, 120, 180)], [0.9]))
        self.assertEqual(detections[1], ([(20, 40, 80, 120)], [0.8]))

    def test_cached_evaluation_manifest_validates_single_video_features(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            cache_path = Path(temporary_dir) / 'test.pt'
            torch.save({
                'records': [{
                    'visual_features': torch.zeros(32, 1792),
                    'rppg': torch.zeros(240),
                    'label': 1,
                    'source_video': 'sample.mp4',
                }]
            }, cache_path)

            dataset = CachedFeatureManifest(str(cache_path))
            sample = dataset[0]

        self.assertEqual(tuple(sample['visual_features'].shape), (32, 1792))
        self.assertEqual(tuple(sample['rppg'].shape), (240,))
        self.assertEqual(sample['labels'].item(), 1.0)
        self.assertEqual(infer_model_kind({'architecture': 'BioVisionMultiHarmonic'}, 'auto'), 'multi-harmonic')
        self.assertEqual(infer_model_kind({'model_states': [{}]}, 'auto'), 'ensemble')


class TestCachedTrainerModels(unittest.TestCase):
    def test_builds_both_cached_architectures(self):
        visual = torch.zeros(2, 32, 1792)
        rppg = torch.zeros(2, 240)

        for model_kind, expected_type in (
            ('quality-gated', QualityGatedFusionModel),
            ('multi-harmonic', BioVisionMultiHarmonic),
        ):
            model = build_training_model(model_kind).eval()
            with torch.inference_mode():
                logits = model(visual, rppg)

            self.assertIsInstance(model, expected_type)
            self.assertEqual(tuple(logits.shape), (2,))

    def test_builds_loadable_validation_calibrated_ensemble(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            temporary_path = Path(temporary_dir)
            validation_path = temporary_path / 'val.pt'
            checkpoint_paths = [
                temporary_path / f'seed{seed}.pt'
                for seed in (42, 101)
            ]
            torch.save({
                'records': [
                    {
                        'visual_features': torch.randn(32, 1792),
                        'rppg': torch.zeros(240),
                        'label': label,
                    }
                    for label in (0, 1, 0, 1)
                ]
            }, validation_path)
            for seed, checkpoint_path in zip((42, 101), checkpoint_paths):
                model = BioVisionMultiHarmonic()
                torch.save({
                    'architecture': 'BioVisionMultiHarmonic',
                    'seed': seed,
                    'model_state_dict': model.state_dict(),
                }, checkpoint_path)

            output_path = temporary_path / 'ensemble.pt'
            ensemble_checkpoint = build_ensemble(
                checkpoint_paths,
                validation_path,
                output_path,
                batch_size=2,
            )
            loaded_checkpoint = torch.load(output_path, map_location='cpu', weights_only=False)
            model = load_evaluation_model(loaded_checkpoint, 'ensemble', 'visual-rppg')

        self.assertIsInstance(model, BioVisionEnsemble)
        self.assertEqual(ensemble_checkpoint['seeds'], [42, 101])
        self.assertGreaterEqual(ensemble_checkpoint['optimal_threshold'], 0.1)
        self.assertLessEqual(ensemble_checkpoint['optimal_threshold'], 0.9)


if __name__ == '__main__':
    unittest.main()
