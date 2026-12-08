from __future__ import annotations

import inspect
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Bloque convolucional base: Conv 3x3 + BatchNorm + ReLU, con segunda conv y MaxPool opcionales."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        double_conv: bool = False,
        use_pool: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if double_conv:
            layers.extend(
                [
                    nn.Conv2d(
                        out_channels, out_channels, kernel_size=3, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
        if use_pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomFaceCNN(nn.Module):
    """CNN propia para extraer embeddings faciales normalizados con L2."""

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 256,
        num_blocks: int = 5,
        dropout: float = 0.3,
        classify: bool = True,
    ) -> None:
        super().__init__()
        if num_blocks not in (4, 5):
            raise ValueError("num_blocks debe ser 4 o 5.")

        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.classify = classify

        if num_blocks == 4:
            specs = [
                (3, 32, False, True),
                (32, 64, False, True),
                (64, 128, True, True),
                (128, 256, True, False),
            ]
        else:
            specs = [
                (3, 32, False, True),
                (32, 64, False, True),
                (64, 128, True, True),
                (128, 256, True, True),
                (256, 256, True, False),
            ]

        self.features = nn.Sequential(
            *[
                ConvBlock(in_c, out_c, double_conv=dbl, use_pool=pool)
                for in_c, out_c, dbl, pool in specs
            ]
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        last_channels = specs[-1][1]
        self.embedding_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(last_channels, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve el embedding normalizado L2 a partir del tensor RGB en [-1, 1]."""
        feat = self.features(x)
        pooled = self.global_pool(feat).flatten(1)
        emb = self.embedding_head(pooled)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_embedding(x)
        if self.classify:
            return self.classifier(emb)
        return emb

    def count_parameters(self) -> int:
        """Cantidad total de parámetros entrenables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def export_embedding_onnx(
    model: CustomFaceCNN,
    onnx_path: Path | str,
    face_size: int = 112,
    opset_version: int = 17,
) -> Path:
    """Exporta la red a ONNX en modo extracción de embeddings (sin la capa clasificadora)."""
    target_path = Path(onnx_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    orig_classify = model.classify
    orig_training = model.training
    orig_device = next(model.parameters()).device

    try:
        model.classify = False
        model.eval()
        model.to("cpu")

        dummy_input = torch.randn(1, 3, face_size, face_size, dtype=torch.float32)
        export_kwargs: dict[str, object] = {
            "input_names": ["input"],
            "output_names": ["embedding"],
            "dynamic_axes": {"input": {0: "batch"}, "embedding": {0: "batch"}},
            "opset_version": opset_version,
        }
        # En PyTorch 2.9+ desactivamos dynamo para no depender de onnxscript
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False

        torch.onnx.export(model, dummy_input, str(target_path), **export_kwargs)
    finally:
        model.classify = orig_classify
        model.to(orig_device)
        model.train(orig_training)

    return target_path
