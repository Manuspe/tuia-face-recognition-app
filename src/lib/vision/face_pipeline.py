from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def clip_box(
    x1: int, y1: int, x2: int, y2: int, height: int, width: int
) -> tuple[int, int, int, int]:
    """Limita las coordenadas de la caja a los bordes de la imagen."""
    x1 = max(0, min(int(x1), width - 1))
    x2 = max(0, min(int(x2), width))
    y1 = max(0, min(int(y1), height - 1))
    y2 = max(0, min(int(y2), height))
    if x2 <= x1:
        x2 = min(x1 + 1, width)
    if y2 <= y1:
        y2 = min(y1 + 1, height)
    return x1, y1, x2, y2


def expand_box(
    box: tuple[int, int, int, int], margin: float, height: int, width: int
) -> tuple[int, int, int, int]:
    """Agranda la caja con un margen relativo a cada lado sin salirse de la imagen."""
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    dx = int(round(bw * margin))
    dy = int(round(bh * margin))
    return clip_box(x1 - dx, y1 - dy, x2 + dx, y2 + dy, height, width)


def load_scrfd_detector(
    detector_path: Path | str | None = None,
    det_score_threshold: float = 0.5,
    det_input_size: int = 640,
    use_gpu: bool = False,
) -> Any:
    """Carga el detector SCRFD desde un archivo .onnx local o desde el paquete buffalo_l."""
    from insightface.app import FaceAnalysis
    from insightface.model_zoo import get_model

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_gpu
        else ["CPUExecutionProvider"]
    )
    ctx_id = 0 if use_gpu else -1
    input_wh = (int(det_input_size), int(det_input_size))

    if detector_path is not None:
        dp = Path(detector_path)
        if not dp.exists():
            raise FileNotFoundError(f"No se encontró el archivo del detector: {dp}")
        detector = get_model(str(dp), providers=providers)
        # Cuando se carga directo con get_model, prepare recibe input_size en lugar de det_size
        detector.prepare(
            ctx_id=ctx_id,
            input_size=input_wh,
            det_thresh=float(det_score_threshold),
        )
        return detector

    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection"],
        providers=providers,
    )
    app.prepare(
        ctx_id=ctx_id,
        det_size=input_wh,
        det_thresh=float(det_score_threshold),
    )
    return app.det_model


def _parse_scrfd_detections(
    bboxes: np.ndarray | None,
    kpss: np.ndarray | None,
    height: int,
    width: int,
    det_score_threshold: float,
    min_face_size: int,
    pad: int = 0,
) -> list[dict[str, Any]]:
    """Convierte las salidas crudas de SCRFD en detecciones ordenadas y ajustadas a la imagen original."""
    if bboxes is None or len(bboxes) == 0:
        return []

    detections: list[dict[str, Any]] = []
    for idx, raw_box in enumerate(bboxes):
        score = float(raw_box[4]) if len(raw_box) >= 5 else 1.0
        if score < det_score_threshold:
            continue

        x1, y1, x2, y2 = clip_box(
            int(round(float(raw_box[0]) - pad)),
            int(round(float(raw_box[1]) - pad)),
            int(round(float(raw_box[2]) - pad)),
            int(round(float(raw_box[3]) - pad)),
            height,
            width,
        )
        if min(x2 - x1, y2 - y1) < min_face_size:
            continue

        kps = (
            np.asarray(kpss[idx], dtype=np.float32) - float(pad)
            if kpss is not None and idx < len(kpss)
            else None
        )
        detections.append({"bbox": (x1, y1, x2, y2), "score": score, "kps": kps})

    detections.sort(key=lambda item: item["score"], reverse=True)
    return detections


def detect_faces_with_landmarks(
    detector: Any,
    image_bgr: np.ndarray,
    det_score_threshold: float = 0.5,
    min_face_size: int = 20,
) -> list[dict[str, Any]]:
    """Detecta rostros y sus 5 puntos clave sobre una imagen BGR, ordenados por confianza."""
    if image_bgr is None or image_bgr.size == 0:
        return []

    height, width = image_bgr.shape[:2]
    bboxes, kpss = detector.detect(image_bgr, max_num=0, metric="default")
    detections = _parse_scrfd_detections(
        bboxes, kpss, height, width, det_score_threshold, min_face_size, pad=0
    )
    if detections:
        return detections

    # Fallback con padding para retratos recortados muy cerca del borde,
    # donde SCRFD suele fallar por falta de contexto alrededor del rostro.
    pad = max(32, int(round(max(height, width) * 0.4)))
    padded = cv2.copyMakeBorder(
        image_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    bboxes_pad, kpss_pad = detector.detect(padded, max_num=0, metric="default")
    return _parse_scrfd_detections(
        bboxes_pad, kpss_pad, height, width, det_score_threshold, min_face_size, pad=pad
    )


def align_face_from_landmarks(
    image_bgr: np.ndarray, kps: np.ndarray, face_size: int = 112
) -> np.ndarray:
    """Alinea y recorta el rostro en BGR usando los 5 landmarks (ojos, nariz y boca)."""
    from insightface.utils import face_align

    landmarks = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    norm_size = (
        face_size if (face_size % 112 == 0 or face_size % 128 == 0) else 112
    )
    aligned_bgr = face_align.norm_crop(
        image_bgr, landmark=landmarks, image_size=norm_size
    )
    if norm_size != face_size:
        aligned_bgr = cv2.resize(
            aligned_bgr, (face_size, face_size), interpolation=cv2.INTER_LINEAR
        )
    return np.ascontiguousarray(aligned_bgr, dtype=np.uint8)


def preprocess_face_bgr(face_bgr: np.ndarray, face_size: int = 112) -> np.ndarray:
    """Pasa el recorte BGR a RGB, escala los píxeles a [-1, 1] y arma el tensor (1, 3, H, W)."""
    if face_bgr.shape[:2] != (face_size, face_size):
        face_bgr = cv2.resize(
            face_bgr, (face_size, face_size), interpolation=cv2.INTER_LINEAR
        )
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    normalized = (rgb.astype(np.float32) - 127.5) / 127.5
    chw = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def l2_normalize(embedding: np.ndarray) -> np.ndarray:
    """Aplana el vector a 1D float32 y lo normaliza con norma L2."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return vec
