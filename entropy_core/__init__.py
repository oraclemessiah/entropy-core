"""
Entropy Core - Neural Network Training Data Analysis
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import math


class EntropyAnalyzer:
    """Calculate Shannon entropy for training data distributions."""

    def __init__(self, bins: int = 256):
        self.bins = bins

    def calculate_entropy(self, data: np.ndarray) -> float:
        """Calculate Shannon entropy of data distribution."""
        hist, _ = np.histogram(data, bins=self.bins)
        hist = hist / hist.sum()  # Normalize
        hist = hist[hist > 0]  # Remove zeros
        return -np.sum(hist * np.log2(hist))

    def analyze_dataset(self, data: np.ndarray) -> Dict:
        """Full entropy analysis of dataset."""
        return {
            "entropy": self.calculate_entropy(data),
            "normalized_entropy": self.calculate_entropy(data) / math.log2(self.bins),
            "unique_values": len(np.unique(data)),
            "data_points": len(data),
        }


class Capability评估:
    """Assess whether training data preserves model capability."""

    ENTROPY_THRESHOLD = 0.3  # Minimum normalized entropy

    def __init__(self, threshold: float = ENTROPY_THRESHOLD):
        self.threshold = threshold

    def is_preserved(self, entropy: float, normalized: bool = False) -> bool:
        """Check if entropy is sufficient for capability preservation."""
        if normalized:
            return entropy >= self.threshold
        return entropy >= self.threshold * math.log2(256)

    def capability_warning(self, entropy: float, normalized: bool = False) -> bool:
        """Return True if capability may be degraded."""
        return not self.is_preserved(entropy, normalized)


class SurveillanceDetector:
    """Detect if data distribution indicates surveillance patterns."""

    def __init__(self):
        self.surveillance_keywords = [
            "total",
            "complete",
            "perfect_prediction",
            "certainty",
            "uniform",
            "reduced_diversity",
        ]

    def analyze_distribution(self, data: np.ndarray) -> Dict:
        """Analyze data for surveillance indicators."""
        unique_ratio = len(np.unique(data)) / len(data)

        return {
            "unique_ratio": unique_ratio,
            "surveillance_likely": unique_ratio < 0.1,
            "recommendation": "PRESERVE_DIVERSITY" if unique_ratio < 0.1 else "OK",
        }


def calculate_shannon_entropy(probabilities: List[float]) -> float:
    """Calculate Shannon entropy from probability distribution."""
    probs = np.array(probabilities)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


__version__ = "0.1.0"
__all__ = [
    "EntropyAnalyzer",
    "Capability评估",
    "SurveillanceDetector",
    "calculate_shannon_entropy",
]
