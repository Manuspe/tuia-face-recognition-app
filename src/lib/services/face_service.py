from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
import onnxruntime
from lib.schemas import EmbeddingRecord, FaceDetection, PredictResult, AlignedFace
from lib.storage.base import EmbeddingStoreProtocol
from lib.vision.face_pipeline import (
    align_face_from_landmarks,
    detect_faces_with_landmarks,
    expand_box,
    l2_normalize,
    load_scrfd_detector,
    preprocess_face_bgr,
)
import os 
import logging

logger = logging.getLogger(__name__)


class FaceService:
    def __init__(
        self,
        store: EmbeddingStoreProtocol,
        similarity_metric: str,
        similarity_threshold: float,
        face_size: int,
        model_path: Path,
        output_path: Path = Path("output"),
        detector_path: Path | None = None,
        det_score_threshold: float = 0.5,
        det_input_size: int = 640,
        min_face_size: int = 20,
        align_margin: float = 0.5,
    ) -> None:
        self.store = store
        self.similarity_metric = similarity_metric
        self.similarity_threshold = similarity_threshold
        self.face_size = face_size
        self.model: any = self._load_model(model_path)
        self.output_path = output_path
        self.det_score_threshold = det_score_threshold
        self.det_input_size = det_input_size
        self.min_face_size = min_face_size
        self.align_margin = align_margin
        self.detector: any = self._load_detector(detector_path)

        os.makedirs(self.output_path, exist_ok=True)

    @staticmethod
    def _clip_xyxy(
        x1: int, y1: int, x2: int, y2: int, height: int, width: int
    ) -> tuple[int, int, int, int]:
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))
        if x2 <= x1:
            x2 = min(x1 + 1, width)
        if y2 <= y1:
            y2 = min(y1 + 1, height)
        return x1, y1, x2, y2

    @staticmethod
    def _kps_to_keypoints_dict(kps: np.ndarray | None) -> dict[str, list[int]]:
        if kps is None or len(kps) == 0:
            return {}
        return {
            f"k{i}": [int(round(float(kps[i, 0]))), int(round(float(kps[i, 1])))]
            for i in range(len(kps))
        }


    def _load_model(self, model_path: Path) -> any:
        mp = Path(model_path)
        if not mp.exists():
            raise ValueError(f"Model path does not exist: {model_path}")
        suf = mp.suffix.lower()
        if suf == ".pth":
            return torch.load(mp, map_location="cpu", weights_only=False)
        if suf == ".onnx":
            return onnxruntime.InferenceSession(str(mp))
        raise ValueError(f"Unsupported model format (expected .pth or .onnx): {model_path}")

    def _load_detector(self, detector_path: Path | None) -> any:
        """Carga una sola vez el detector SCRFD al iniciar el servicio."""
        return load_scrfd_detector(
            detector_path=detector_path,
            det_score_threshold=self.det_score_threshold,
            det_input_size=self.det_input_size,
            use_gpu=False,
        )

    def _load_image(self, source_path: str) -> np.ndarray:
        image = cv2.imread(source_path)
        if image is None:
            raise ValueError(f"Could not read image: {source_path}")
        # BGR uint8 (InsightFace / OpenCV convention)
        return image
    
    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        """Intersection over union between two boxes (x1, y1, x2, y2)."""
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return float(inter / union) if union > 0 else 0.0
    
    def detect_faces(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detecta rostros en la imagen BGR y devuelve la lista de cajas (x1, y1, x2, y2)."""
        if image is None or image.size == 0:
            return []
        height, width = image.shape[:2]
        detections = detect_faces_with_landmarks(
            self.detector,
            image,
            det_score_threshold=self.det_score_threshold,
            min_face_size=self.min_face_size,
        )
        return [
            self._clip_xyxy(
                det["bbox"][0], det["bbox"][1], det["bbox"][2], det["bbox"][3],
                height,
                width,
            )
            for det in detections
        ]

    def _match_detection_by_iou(
        self,
        detections: list[dict],
        target_box: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> tuple[dict | None, float]:
        """Busca la detección con mayor IoU respecto a la caja original."""
        best_det: dict | None = None
        best_iou = -1.0
        for det in detections:
            bx1, by1, bx2, by2 = det["bbox"]
            shifted = np.array(
                [bx1 + offset_x, by1 + offset_y, bx2 + offset_x, by2 + offset_y],
                dtype=np.float32,
            )
            iou_val = self._iou(shifted, target_box)
            if iou_val > best_iou:
                best_iou = iou_val
                kps = det["kps"]
                shifted_kps = (
                    kps + np.array([offset_x, offset_y], dtype=np.float32)
                    if kps is not None
                    else None
                )
                best_det = {
                    "bbox": tuple(int(v) for v in shifted),
                    "score": det["score"],
                    "kps": shifted_kps,
                }
        return best_det, best_iou

    def align_face(
        self, image: np.ndarray, box: tuple[int, int, int, int]
    ) -> AlignedFace:
        """
        Obtiene los 5 landmarks alrededor de la caja y alinea el rostro a face_size.
        Los keypoints se guardan relativos a (x1, y1) porque el frontend les suma ese origen.
        """
        height, width = image.shape[:2]
        x1, y1, x2, y2 = self._clip_xyxy(box[0], box[1], box[2], box[3], height, width)
        target_box = np.array([x1, y1, x2, y2], dtype=np.float32)

        rx1, ry1, rx2, ry2 = expand_box((x1, y1, x2, y2), self.align_margin, height, width)
        roi = image[ry1:ry2, rx1:rx2]
        roi_dets = detect_faces_with_landmarks(
            self.detector,
            roi,
            det_score_threshold=self.det_score_threshold,
            min_face_size=self.min_face_size,
        )
        best_det, best_iou = self._match_detection_by_iou(
            roi_dets, target_box, offset_x=rx1, offset_y=ry1
        )

        # Si en el recorte no engancha bien la cara, se prueba sobre la imagen entera
        if best_det is None or best_iou < 0.2:
            full_dets = detect_faces_with_landmarks(
                self.detector,
                image,
                det_score_threshold=self.det_score_threshold,
                min_face_size=self.min_face_size,
            )
            full_det, full_iou = self._match_detection_by_iou(full_dets, target_box)
            if full_det is not None and full_iou > best_iou:
                best_det = full_det

        if best_det is not None and best_det["kps"] is not None:
            kps_global = best_det["kps"]
            aligned_bgr = align_face_from_landmarks(
                image, kps_global, face_size=self.face_size
            )
            kps_rel = kps_global - np.array([x1, y1], dtype=np.float32)
        else:
            crop = image[y1:y2, x1:x2]
            aligned_bgr = cv2.resize(
                crop, (self.face_size, self.face_size), interpolation=cv2.INTER_LINEAR
            )
            kps_rel = None

        return AlignedFace(
            bbox=[x1, y1, x2, y2],
            keypoints=kps_rel,
            image=aligned_bgr,
        )

    def extract_embedding_from_face(self, face: AlignedFace) -> list[float]:
        """Extrae el embedding del rostro alineado y lo devuelve normalizado con L2."""
        if face.embedding is not None:
            emb = l2_normalize(np.asarray(face.embedding, dtype=np.float32))
            return [float(v) for v in emb.tolist()]

        inp = preprocess_face_bgr(face.image, face_size=self.face_size)

        if isinstance(self.model, onnxruntime.InferenceSession):
            input_name = self.model.get_inputs()[0].name
            raw_out = self.model.run(None, {input_name: inp})[0]
        elif isinstance(self.model, torch.nn.Module):
            self.model.eval()
            with torch.no_grad():
                tensor = torch.from_numpy(inp)
                out = (
                    self.model.extract_embedding(tensor)
                    if hasattr(self.model, "extract_embedding")
                    else self.model(tensor)
                )
                raw_out = out.cpu().numpy()
        else:
            raise ValueError(f"Formato de modelo no soportado: {type(self.model)}")

        emb = l2_normalize(raw_out)
        return [float(v) for v in emb.tolist()]
        
    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _l2_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        dist = float(np.linalg.norm(a - b))
        return 1.0 / (1.0 + dist)

    def similarity(self, query: list[float], ref: list[float]) -> float:
        a = np.asarray(query, dtype=np.float32)
        b = np.asarray(ref, dtype=np.float32)
        if self.similarity_metric.lower() == "l2":
            return self._l2_similarity(a, b)
        return self._cosine(a, b)

    def identify(self, query_embedding: list[float]) -> tuple[str, float]:
        records = self.store.all()
        if not records:
            return "unknown", 0.0

        best_label = "unknown"
        best_score = -1.0
        for record in records:
            score = self.similarity(query_embedding, record.embedding)
            if score > best_score:
                best_score = score
                best_label = record.etiqueta

        if best_score < self.similarity_threshold:
            return "unknown", max(best_score, 0.0)
        return best_label, best_score

    def register_identity(
        self, identity: str, image_path: str, metadata: dict[str, object]
    ) -> EmbeddingRecord:
        image = self._load_image(image_path)
        faces = self.detect_faces(image)

        if len(faces) != 1:
            raise ValueError("Exactly one face must be detected for identity registration.")
        
        logger.info(f"Face detected: {faces[0]}")

        box = faces[0]
        aligned = self.align_face(image, box)
        embedding = self.extract_embedding_from_face(aligned)

        img_id = str(uuid4())
        img_output_path = self.output_path / f"img_{img_id}.jpg"
        
        record = EmbeddingRecord(
            id_imagen=str(uuid4()),
            embedding=embedding,
            path=str(img_output_path),
            etiqueta=identity,
            metadata=metadata,
        )
        self.store.append(record)

        cv2.imwrite(str(img_output_path), aligned.image)
        logger.info(f"Identity registered: {identity} with image: {image_path}")
        return record

    def predict(self, source_path: str, output_path: Path) -> str:
        image = self._load_image(source_path)
        faces = self.detect_faces(image)
        detections: list[FaceDetection] = []
        for (x1, y1, x2, y2) in faces:
            aligned = self.align_face(image, (x1, y1, x2, y2))
            embedding = self.extract_embedding_from_face(aligned)
            label, score = self.identify(embedding)
            kps = getattr(aligned, "keypoints", None)
            kps_arr = np.asarray(kps) if kps is not None else None
            detections.append(
                FaceDetection(
                    bbox=[x1, y1, x2, y2],
                    keypoints=self._kps_to_keypoints_dict(kps_arr),
                    label=label,
                    score=round(float(score), 4),
                )
            )

        detected_people = sorted({item.label for item in detections if item.label != "unknown"})
        result_payload = PredictResult(
            source_path=source_path,
            detections=detections,
            detected_people=detected_people,
        )
        output_path.mkdir(parents=True, exist_ok=True)
        result_file = output_path / f"result-{uuid4()}.json"
        result_file.write_text(
            json.dumps(result_payload.model_dump(), ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        return str(result_file)
