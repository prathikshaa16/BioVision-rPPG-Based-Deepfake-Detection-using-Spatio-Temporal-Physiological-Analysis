from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
import cv2
try:
    from facenet_pytorch import MTCNN
    _HAS_FACENET = True
except ImportError:
    MTCNN = None
    _HAS_FACENET = False

import torch
from .config import FACE_MARGIN, TARGET_FACE_SIZE


class FaceProcessor:
    def __init__(self, device: Optional[str] = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if _HAS_FACENET and MTCNN is not None:
            self.detector = MTCNN(keep_all=True, device=self.device)
            self._use_mtcnn = True
        else:
            self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self._use_mtcnn = False

    def detect_faces(
        self,
        bgr_frame: 'np.ndarray',
        max_det_dim: int = 640,
    ) -> Tuple[List[Tuple[int, int, int, int]], Optional[List[float]]]:
        """Detect faces in a BGR OpenCV frame.

        Returns (boxes, probs) where each box is (x1, y1, x2, y2) in pixels
        (face region without margin) and probs are detection confidences.
        Returns ([], None) when no face is found.
        """
        h, w = bgr_frame.shape[:2]
        scale = 1.0
        det_frame = bgr_frame
        if max_det_dim and max(h, w) > max_det_dim:
            scale = max_det_dim / float(max(h, w))
            det_frame = cv2.resize(
                bgr_frame,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        inv_scale = 1.0 / scale

        if self._use_mtcnn:
            rgb = det_frame[:, :, ::-1]
            pil = Image.fromarray(rgb)
            boxes, probs = self.detector.detect(pil)
            if boxes is None or len(boxes) == 0:
                return [], None
            int_boxes = [
                (
                    max(0, int(round(box[0] * inv_scale))),
                    max(0, int(round(box[1] * inv_scale))),
                    min(w, int(round(box[2] * inv_scale))),
                    min(h, int(round(box[3] * inv_scale))),
                )
                for box in boxes
            ]
            prob_list = [float(p) for p in probs] if probs is not None else None
            return int_boxes, prob_list
        else:
            gray = cv2.cvtColor(det_frame, cv2.COLOR_BGR2GRAY)
            min_face_dim = max(1, int(round(30 * scale)))
            faces = self.detector.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=4,
                minSize=(min_face_dim, min_face_dim),
            )
            if len(faces) == 0:
                return [], None
            boxes = [
                (
                    max(0, int(round(x * inv_scale))),
                    max(0, int(round(y * inv_scale))),
                    min(w, int(round((x + fw) * inv_scale))),
                    min(h, int(round((y + fh) * inv_scale))),
                )
                for (x, y, fw, fh) in faces
            ]
            probs = [0.95] * len(boxes)
            return boxes, probs

    def detect_faces_batch(
        self,
        bgr_frames: List['np.ndarray'],
        max_det_dim: int = 640,
    ) -> List[Tuple[List[Tuple[int, int, int, int]], Optional[List[float]]]]:
        """Detect faces in chunks to amortize MTCNN overhead across frames."""
        if not bgr_frames:
            return []
        if not self._use_mtcnn:
            return [self.detect_faces(frame, max_det_dim=max_det_dim) for frame in bgr_frames]

        prepared = []
        for frame in bgr_frames:
            h, w = frame.shape[:2]
            scale = min(1.0, max_det_dim / float(max(h, w))) if max_det_dim else 1.0
            det_frame = (
                cv2.resize(
                    frame,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
                if scale < 1.0
                else frame
            )
            prepared.append((det_frame, 1.0 / scale, w, h))

        results = []
        for start in range(0, len(prepared), 16):
            chunk = prepared[start:start + 16]
            images = [Image.fromarray(frame[:, :, ::-1]) for frame, _, _, _ in chunk]
            boxes_batch, probs_batch = self.detector.detect(images)
            if boxes_batch is None:
                boxes_batch = [None] * len(chunk)
            elif len(chunk) == 1 and isinstance(boxes_batch, np.ndarray):
                boxes_batch = [boxes_batch]
            if probs_batch is None:
                probs_batch = [None] * len(chunk)
            elif len(chunk) == 1 and isinstance(probs_batch, np.ndarray):
                probs_batch = [probs_batch]
            if len(boxes_batch) != len(chunk) or len(probs_batch) != len(chunk):
                raise RuntimeError('MTCNN returned a result count that does not match the input batch')

            for (_, inv_scale, w, h), boxes, probs in zip(chunk, boxes_batch, probs_batch):
                if boxes is None or len(boxes) == 0:
                    results.append(([], None))
                    continue
                int_boxes = [
                    (
                        max(0, int(round(box[0] * inv_scale))),
                        max(0, int(round(box[1] * inv_scale))),
                        min(w, int(round(box[2] * inv_scale))),
                        min(h, int(round(box[3] * inv_scale))),
                    )
                    for box in boxes
                ]
                prob_list = [float(prob) for prob in probs] if probs is not None else None
                results.append((int_boxes, prob_list))
        return results

    def crop_face_box(self, bgr_frame: 'np.ndarray', box: Tuple[int, int, int, int]) -> Image.Image:
        """Crop and resize a single detected face box with configured margin."""
        h, w = bgr_frame.shape[:2]
        rgb = bgr_frame[:, :, ::-1]
        pil = Image.fromarray(rgb)
        x1, y1, x2, y2 = [int(x) for x in box]
        x1 = max(0, x1 - FACE_MARGIN)
        y1 = max(0, y1 - FACE_MARGIN)
        x2 = min(w, x2 + FACE_MARGIN)
        y2 = min(h, y2 + FACE_MARGIN)
        return pil.crop((x1, y1, x2, y2)).resize(TARGET_FACE_SIZE)

    def detect_and_crop(self, bgr_frame: 'np.ndarray') -> Optional[List[Image.Image]]:
        """Detect faces in a BGR OpenCV frame and return list of cropped PIL images.

        Returns empty list if no face is detected.
        """
        boxes, _ = self.detect_faces(bgr_frame)
        if not boxes:
            return []
        return [self.crop_face_box(bgr_frame, box) for box in boxes]

    def preprocess_pil(self, pil_img: Image.Image):
        """Return torch tensor normalized with ImageNet mean/std shape [3,224,224]"""
        from torchvision import transforms

        transform = transforms.Compose([
            transforms.Resize(TARGET_FACE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        return transform(pil_img)
