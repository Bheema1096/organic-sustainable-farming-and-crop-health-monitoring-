"""
GreenAI Neural Network Architectures
====================================
Project: GreenAI - AI-Powered Sustainable Organic Farming and Crop Health Monitoring

This module provides two distinct computer vision architectures:
1. CustomCNN: Standard 4-block Convolutional Neural Network (Baseline)
2. GreenMobileNetV2: Edge-optimized MobileNetV2 with depthwise separable convolutions
   (Green AI model optimized for low latency, low FLOPs, and edge/mobile deployment).
"""

import time
import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, Any, Tuple


# ==============================================================================
# 1. Custom CNN (Baseline Deep Learning Model)
# ==============================================================================
class CustomCNN(nn.Module):
    """
    A 4-block Convolutional Neural Network serving as the baseline standard AI model.
    Uses standard 2D convolutions, Batch Normalization, ReLU activations, Max Pooling,
    and Dropout for regularization.
    """

    def __init__(self, num_classes: int = 38, in_channels: int = 3):
        super(CustomCNN, self).__init__()
        self.name = "Custom CNN (Baseline)"
        self.architecture_type = "Standard Convolutional AI"

        # Block 1: 3 -> 32 filters, 224x224 -> 112x112
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 2: 32 -> 64 filters, 112x112 -> 56x56
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 3: 64 -> 128 filters, 56x56 -> 28x28
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 4: 128 -> 256 filters, 28x28 -> 14x14
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Adaptive average pooling to 7x7
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))

        # Fully connected classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.adaptive_pool(x)
        out = self.classifier(x)
        return out


# ==============================================================================
# 2. Green MobileNetV2 (Edge-Optimized Architecture)
# ==============================================================================
class GreenMobileNetV2(nn.Module):
    """
    MobileNetV2 architecture fine-tuned for PlantVillage 38-class crop disease detection.
    Features depthwise separable convolutions and inverted residual bottlenecks.
    Consumes ~8-9x fewer FLOPs than standard convolutions, enabling ultra-fast
    low-energy inference on edge devices (smartphones, Raspberry Pi, drones).
    """

    def __init__(self, num_classes: int = 38, pretrained: bool = True):
        super(GreenMobileNetV2, self).__init__()
        self.name = "MobileNetV2 (Green AI)"
        self.architecture_type = "Edge-Optimized Lightweight AI"

        # Load MobileNetV2 backbone
        try:
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v2(weights=weights)
        except Exception:
            # Fallback for older torchvision versions
            self.backbone = models.mobilenet_v2(pretrained=pretrained)

        # Replace classification head with custom PlantVillage classifier
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ==============================================================================
# 3. EfficientNet-B0 (Advanced State-of-the-Art Architecture)
# ==============================================================================
class GreenEfficientNetB0(nn.Module):
    """
    EfficientNet-B0 architecture fine-tuned for PlantVillage 38-class crop disease detection.
    Features compound scaling (depth, width, resolution) with squeeze-and-excitation (SE) blocks
    and inverted residual bottleneck (MBConv) layers. Achieves higher accuracy than MobileNetV2
    through neural architecture search (NAS) optimized scaling coefficients while maintaining
    computational efficiency. Represents the advanced/state-of-the-art model tier.
    """

    def __init__(self, num_classes: int = 38, pretrained: bool = True):
        super(GreenEfficientNetB0, self).__init__()
        self.name = "EfficientNet-B0 (Advanced)"
        self.architecture_type = "Advanced NAS-Optimized AI"

        # Load EfficientNet-B0 backbone
        try:
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
        except Exception:
            # Fallback for older torchvision versions
            self.backbone = models.efficientnet_b0(pretrained=pretrained)

        # Replace classification head with custom PlantVillage classifier
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ==============================================================================
# 4. Model Profiling & Green AI Utility Functions
# ==============================================================================
def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Returns (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model_size_mb(model: nn.Module) -> float:
    """Calculates model parameter size in Megabytes (MB)."""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def benchmark_inference_speed(
    model: nn.Module,
    device: torch.device,
    input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    num_runs: int = 50,
    warmup: int = 10,
) -> Dict[str, float]:
    """
    Benchmarks model inference latency (ms) and throughput (FPS).
    Crucial for comparing Custom CNN vs. Green MobileNetV2.
    """
    model.eval()
    model.to(device)
    dummy_input = torch.randn(input_shape).to(device)

    # Warmup runs
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)

    # Timing runs
    timings = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

            _ = model(dummy_input)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            timings.append((end - start) * 1000.0)  # Convert to ms

    avg_latency_ms = sum(timings) / len(timings)
    fps = 1000.0 / avg_latency_ms if avg_latency_ms > 0 else 0.0

    return {
        "avg_latency_ms": round(avg_latency_ms, 2),
        "min_latency_ms": round(min(timings), 2),
        "max_latency_ms": round(max(timings), 2),
        "throughput_fps": round(fps, 1),
    }


def get_model(
    model_name: str,
    num_classes: int = 38,
    pretrained: bool = True,
) -> nn.Module:
    """
    Factory function to instantiate any of the three models.
    Options: 'cnn', 'custom_cnn', 'mobilenet', 'mobilenet_v2',
             'efficientnet', 'efficientnet_b0', 'advanced'.
    """
    name_clean = model_name.lower().replace("-", "_").replace(" ", "")
    if "efficientnet" in name_clean or "advanced" in name_clean:
        return GreenEfficientNetB0(num_classes=num_classes, pretrained=pretrained)
    elif "mobilenet" in name_clean:
        return GreenMobileNetV2(num_classes=num_classes, pretrained=pretrained)
    elif "cnn" in name_clean:
        return CustomCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name '{model_name}'. Choose 'cnn', 'mobilenet', or 'efficientnet'.")
