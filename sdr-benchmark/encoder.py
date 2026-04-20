"""
Encoder Pipeline
=================
Frozen ResNet-18 → PCA whitening → random projection → WTA → SDR
                                                          ↑
                                          contrastive feedback from graph
"""

import numpy as np
from pathlib import Path


class FeatureExtractor:
    """
    Extract embeddings from a frozen pretrained ResNet-18.
    Run once per image, cache to disk. The graph never touches raw pixels.
    """

    def __init__(self, device: str = "auto"):
        import torch
        import torch.nn as nn
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        from torchvision.models import resnet18, ResNet18_Weights
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model = nn.Sequential(*list(model.children())[:-1])
        self.model.eval()
        self.model.to(self.device)

        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @staticmethod
    def _no_grad():
        import torch
        return torch.no_grad()

    def extract_batch(self, images: np.ndarray, batch_size: int = 256) -> np.ndarray:
        import torch
        """
        Extract features from uint8 images of shape (N, H, W, C) or (N, C, H, W).
        Returns float32 array of shape (N, 512).
        """
        all_features = []
        n = len(images)

        with torch.no_grad():
            for start in range(0, n, batch_size):
                batch = images[start:start + batch_size]
                # Handle both HWC and CHW formats
                if batch.ndim == 4 and batch.shape[-1] == 3:
                    # HWC → CHW
                    tensors = []
                    for img in batch:
                        t = self.transform(img)
                        tensors.append(t)
                    batch_tensor = torch.stack(tensors)
                elif batch.ndim == 4 and batch.shape[1] == 3:
                    # Already CHW — just normalize
                    batch_tensor = torch.tensor(batch, dtype=torch.float32) / 255.0
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                    batch_tensor = (batch_tensor - mean) / std
                else:
                    raise ValueError(f"Unexpected image shape: {batch.shape}")

                batch_tensor = batch_tensor.to(self.device)
                features = self.model(batch_tensor).squeeze(-1).squeeze(-1)
                all_features.append(features.detach().cpu().numpy())

        return np.concatenate(all_features, axis=0).astype(np.float32)

    def extract_and_cache(
        self, images: np.ndarray, labels: np.ndarray,
        cache_path: str, batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract features and cache to .npz file."""
        path = Path(cache_path)
        if path.exists():
            data = np.load(path)
            return data["features"], data["labels"]

        print(f"  Extracting features ({len(images)} images)...")
        features = self.extract_batch(images, batch_size)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, features=features, labels=labels)
        print(f"  Cached to {path}")
        return features, labels


class ContrastiveSDREncoder:
    """
    PCA whitening → random projection → WTA sparsification → SDR.
    With online contrastive adaptation from graph feedback.

    Supports two whitening modes:
      - batch: fit() on a sample (Phase 3 approach — faster but peeks at data)
      - online: update_whitening() incrementally (no data peeking — paper-ready)
    """

    def __init__(
        self,
        input_dim: int = 512,
        sdr_dim: int = 2048,
        num_active: int = 80,
        whiten_components: int = 256,
        contrastive_lr: float = 0.0005,
        online_whitening: bool = False,
        whitening_warmup: int = 200,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.sdr_dim = sdr_dim
        self.num_active = num_active
        self.whiten_components = min(whiten_components, input_dim)
        self.contrastive_lr = contrastive_lr
        self.online_whitening = online_whitening
        self.whitening_warmup = whitening_warmup
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.adapt_count = 0

        self.whiten_mean = None
        self.whiten_transform = None
        self.projection = None

        # Online whitening state (Welford's algorithm for running stats)
        self._n = 0
        self._running_mean = np.zeros(input_dim, dtype=np.float64)
        self._running_M2 = np.zeros((input_dim, input_dim), dtype=np.float64)
        self._whitening_dirty = True
        self._recompute_interval = 500   # recompute transform every N samples
        self._last_recompute = 0

    def fit(self, X_sample: np.ndarray):
        """Batch whitening fit. Use for quick experiments."""
        self.whiten_mean = X_sample.mean(axis=0)
        centered = X_sample - self.whiten_mean
        cov = np.cov(centered, rowvar=False)
        cov += 1e-6 * np.eye(self.input_dim)
        evals, evecs = np.linalg.eigh(cov)
        idx = np.argsort(evals)[::-1][:self.whiten_components]
        evals, evecs = evals[idx], evecs[:, idx]
        self.whiten_transform = (
            evecs @ np.diag(1.0 / np.sqrt(evals + 1e-8))
        ).astype(np.float32)

        wd = self.whiten_transform.shape[1]
        rng = np.random.default_rng(self.seed)
        self.projection = rng.standard_normal((wd, self.sdr_dim)).astype(np.float32)
        norms = np.linalg.norm(self.projection, axis=0, keepdims=True)
        self.projection /= (norms + 1e-8)

    def update_whitening(self, x: np.ndarray):
        """
        Online whitening update using Welford's algorithm.
        Call with each new raw input BEFORE encoding.
        Incrementally updates running mean and covariance.
        Recomputes the whitening transform periodically.
        """
        self._n += 1
        delta = x.astype(np.float64) - self._running_mean
        self._running_mean += delta / self._n
        delta2 = x.astype(np.float64) - self._running_mean
        self._running_M2 += np.outer(delta, delta2)

        # Initialize projection matrix on first call
        if self.projection is None:
            rng = np.random.default_rng(self.seed)
            wd = self.whiten_components
            self.projection = rng.standard_normal(
                (wd, self.sdr_dim)).astype(np.float32)
            norms = np.linalg.norm(self.projection, axis=0, keepdims=True)
            self.projection /= (norms + 1e-8)

        # After warmup, periodically recompute the whitening transform
        if (self._n >= self.whitening_warmup and
            (self._n == self.whitening_warmup or
             self._n - self._last_recompute >= self._recompute_interval)):
            self._recompute_whitening()
            self._last_recompute = self._n

    def _recompute_whitening(self):
        """Recompute whitening transform from running statistics."""
        if self._n < 2:
            return
        cov = self._running_M2 / (self._n - 1)
        cov += 1e-6 * np.eye(self.input_dim)
        evals, evecs = np.linalg.eigh(cov)
        idx = np.argsort(evals)[::-1][:self.whiten_components]
        evals, evecs = evals[idx], evecs[:, idx]
        self.whiten_mean = self._running_mean.astype(np.float32)
        self.whiten_transform = (
            evecs @ np.diag(1.0 / np.sqrt(evals + 1e-8))
        ).astype(np.float32)

    def encode(self, x: np.ndarray) -> np.ndarray:
        if self.online_whitening:
            self.update_whitening(x)
        if self.whiten_mean is None or self.whiten_transform is None:
            # During warmup: use raw projection (no whitening yet)
            if self.projection is None:
                # Very first call — return random SDR
                sdr = np.zeros(self.sdr_dim, dtype=np.uint8)
                sdr[self.rng.choice(self.sdr_dim, self.num_active, replace=False)] = 1
                return sdr
            p = x[:self.projection.shape[0]] @ self.projection if x.shape[0] >= self.projection.shape[0] else x @ self.projection[:x.shape[0]]
            sdr = np.zeros(self.sdr_dim, dtype=np.uint8)
            top = np.argpartition(p, -self.num_active)[-self.num_active:]
            sdr[top] = 1
            return sdr
        w = (x - self.whiten_mean) @ self.whiten_transform
        p = w @ self.projection
        sdr = np.zeros(self.sdr_dim, dtype=np.uint8)
        top = np.argpartition(p, -self.num_active)[-self.num_active:]
        sdr[top] = 1
        return sdr

    def encode_batch(self, X: np.ndarray) -> np.ndarray:
        if self.whiten_mean is None or self.whiten_transform is None:
            # Warmup fallback: encode individually (triggers online updates)
            return np.array([self.encode(x) for x in X])
        W = (X - self.whiten_mean) @ self.whiten_transform
        P = W @ self.projection
        sdrs = np.zeros((len(X), self.sdr_dim), dtype=np.uint8)
        for i in range(len(X)):
            top = np.argpartition(P[i], -self.num_active)[-self.num_active:]
            sdrs[i, top] = 1
        return sdrs

    def adapt(self, raw_input: np.ndarray, matched_sdr: np.ndarray, same_class: bool):
        """Hebbian/anti-Hebbian update based on graph feedback."""
        w = (raw_input - self.whiten_mean) @ self.whiten_transform
        input_sdr = self.encode(raw_input)
        shared = (input_sdr == 1) & (matched_sdr == 1)

        if same_class:
            if np.any(shared):
                update = np.outer(w, shared.astype(np.float32))
                self.projection += self.contrastive_lr * update
        else:
            if np.any(shared):
                update = np.outer(w, shared.astype(np.float32))
                self.projection -= self.contrastive_lr * 2.0 * update
            input_only = (input_sdr == 1) & (matched_sdr == 0)
            if np.any(input_only):
                boost = np.outer(w, input_only.astype(np.float32))
                self.projection += self.contrastive_lr * 0.5 * boost

        self.adapt_count += 1
        if self.adapt_count % 100 == 0:
            norms = np.linalg.norm(self.projection, axis=0, keepdims=True)
            self.projection /= (norms + 1e-8)
