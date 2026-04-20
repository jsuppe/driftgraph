"""
Encoder Stability Monitor
===========================
Tracks the contrastive feedback loop for signs of oscillation
or drift (weakness #9). Measures:
  - SDR consistency: does the same input produce the same SDR over time?
  - Projection norm drift: is the projection matrix growing/shrinking?
  - Inter-class separation: are different classes getting more or less separated?
"""

import numpy as np
from collections import defaultdict


class StabilityMonitor:
    """
    Attach to the training loop to track encoder and graph health.
    Call .record() after each learning step, .report() periodically.
    """

    def __init__(self, encoder, probe_inputs: np.ndarray,
                 probe_labels: np.ndarray, interval: int = 100):
        """
        Args:
            encoder: the ContrastiveSDREncoder being monitored
            probe_inputs: fixed set of raw inputs to re-encode periodically
            probe_labels: labels for the probe inputs
            interval: how often to take measurements
        """
        self.encoder = encoder
        self.probe_inputs = probe_inputs.copy()
        self.probe_labels = probe_labels.copy()
        self.interval = interval
        self.step = 0
        self.history = []

        # Baseline SDRs (encoded before any adaptation)
        self.baseline_sdrs = encoder.encode_batch(probe_inputs)

    def record(self):
        """Call after each learning step."""
        self.step += 1
        if self.step % self.interval != 0:
            return

        # 1. SDR consistency: re-encode probes and compare to baseline
        current_sdrs = self.encoder.encode_batch(self.probe_inputs)
        consistencies = []
        for i in range(len(self.probe_inputs)):
            overlap = np.sum(current_sdrs[i] & self.baseline_sdrs[i])
            active = np.sum(self.baseline_sdrs[i])
            consistencies.append(overlap / active if active > 0 else 0)
        avg_consistency = np.mean(consistencies)

        # 2. Projection norm
        if self.encoder.projection is not None:
            proj_norm = np.linalg.norm(self.encoder.projection)
            proj_col_norms = np.linalg.norm(self.encoder.projection, axis=0)
            norm_std = np.std(proj_col_norms)
        else:
            proj_norm = 0
            norm_std = 0

        # 3. Inter-class separation
        unique_labels = np.unique(self.probe_labels)
        if len(unique_labels) >= 2:
            class_centroids = {}
            for lbl in unique_labels:
                mask = self.probe_labels == lbl
                class_centroids[lbl] = current_sdrs[mask].mean(axis=0)

            # Average inter-class distance (1 - overlap)
            separations = []
            for i, l1 in enumerate(unique_labels):
                for l2 in unique_labels[i+1:]:
                    c1, c2 = class_centroids[l1], class_centroids[l2]
                    # Cosine similarity on the float centroids
                    dot = np.dot(c1, c2)
                    n1, n2 = np.linalg.norm(c1), np.linalg.norm(c2)
                    sim = dot / (n1 * n2 + 1e-8)
                    separations.append(1.0 - sim)
            avg_separation = np.mean(separations)
        else:
            avg_separation = 0

        snapshot = {
            "step": self.step,
            "sdr_consistency": avg_consistency,
            "projection_norm": float(proj_norm),
            "projection_norm_std": float(norm_std),
            "class_separation": avg_separation,
        }
        self.history.append(snapshot)

    def report(self) -> dict:
        """Return summary of stability trends."""
        if len(self.history) < 2:
            return {"status": "insufficient data"}

        consistencies = [h["sdr_consistency"] for h in self.history]
        separations = [h["class_separation"] for h in self.history]
        norms = [h["projection_norm"] for h in self.history]

        # Trend detection: is consistency declining?
        if len(consistencies) >= 5:
            recent = np.mean(consistencies[-5:])
            early = np.mean(consistencies[:5])
            consistency_trend = recent - early
        else:
            consistency_trend = 0

        # Is separation improving?
        if len(separations) >= 5:
            recent_sep = np.mean(separations[-5:])
            early_sep = np.mean(separations[:5])
            separation_trend = recent_sep - early_sep
        else:
            separation_trend = 0

        # Oscillation detection: is norm bouncing?
        if len(norms) >= 10:
            diffs = np.diff(norms[-10:])
            sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
            oscillating = sign_changes > 5
        else:
            oscillating = False

        return {
            "status": "stable" if not oscillating else "oscillating",
            "current_consistency": consistencies[-1],
            "consistency_trend": consistency_trend,
            "current_separation": separations[-1],
            "separation_trend": separation_trend,
            "oscillating": oscillating,
            "snapshots": len(self.history),
        }

    def plot(self, save_path: str = "stability.png"):
        """Plot stability metrics over time."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            return

        steps = [h["step"] for h in self.history]
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

        axes[0].plot(steps, [h["sdr_consistency"] for h in self.history],
                     'o-', markersize=3)
        axes[0].set_ylabel("SDR consistency")
        axes[0].set_title("Encoder stability over training")
        axes[0].set_ylim(0, 1.05)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(steps, [h["class_separation"] for h in self.history],
                     's-', color='tab:green', markersize=3)
        axes[1].set_ylabel("Class separation")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(steps, [h["projection_norm"] for h in self.history],
                     'D-', color='tab:orange', markersize=3)
        axes[2].set_ylabel("Projection norm")
        axes[2].set_xlabel("Training step")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
