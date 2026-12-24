"""Unit tests for map bundle stitcher gradient feature fallback."""
from __future__ import annotations

import cv2
import numpy as np

from maapetit.agent.navigation.bundle_stitcher import extract_gradient_features


def test_bundle_stitcher_gradient_feature_fallback() -> None:
    img = np.full((128, 128, 3), 235, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (88, 88), (222, 224, 228), -1)
    grad = extract_gradient_features(img)
    assert grad.shape == (128, 128)
    assert float(grad.max()) > 5.0
