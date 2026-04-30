#!/usr/bin/env python3
"""
Stage 1: SDR Semantic Similarity Preservation
==============================================
Tests whether our SDR encoding pipeline preserves the semantic
similarity structure of dense sentence embeddings.

The core question: if two sentences are semantically similar
(high cosine similarity in embedding space), do their SDR
representations also have high overlap?

If yes → the encoder preserves structure → the graph can learn
meaningful associations from text.

If no → we need a better encoder before proceeding.

Requirements:
    pip install sentence-transformers numpy matplotlib

Usage:
    python test_sdr_text_encoder.py
"""

import numpy as np
import time
from collections import defaultdict

# ─── SDR Encoder (self-contained, mirrors our benchmark encoder) ───

class TextSDREncoder:
    """
    Sentence embedding → PCA whitening → random projection → WTA → SDR
    
    Same pipeline as the CIFAR-100 benchmark encoder, but taking
    sentence embeddings as input instead of ResNet features.
    """

    def __init__(self, input_dim, sdr_dim=2048, num_active=80,
                 whiten_components=None):
        self.input_dim = input_dim
        self.sdr_dim = sdr_dim
        self.num_active = num_active
        self.whiten_components = whiten_components or min(input_dim, 256)
        self.is_fitted = False

    def fit(self, X_sample):
        """Fit whitening transform on a sample of embeddings."""
        self.whiten_mean = X_sample.mean(axis=0)
        centered = X_sample - self.whiten_mean
        cov = np.cov(centered, rowvar=False) + 1e-6 * np.eye(self.input_dim)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        idx = np.argsort(eigenvalues)[::-1][:self.whiten_components]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self.whiten_transform = (
            eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues + 1e-8))
        ).astype(np.float32)

        whitened_dim = self.whiten_transform.shape[1]
        rng = np.random.default_rng(42)
        self.projection = rng.standard_normal(
            (whitened_dim, self.sdr_dim)
        ).astype(np.float32)
        norms = np.linalg.norm(self.projection, axis=0, keepdims=True)
        self.projection /= (norms + 1e-8)
        self.is_fitted = True

    def encode(self, x):
        whitened = (x - self.whiten_mean) @ self.whiten_transform
        projected = whitened @ self.projection
        sdr = np.zeros(self.sdr_dim, dtype=np.uint8)
        top_idx = np.argpartition(projected, -self.num_active)[-self.num_active:]
        sdr[top_idx] = 1
        return sdr

    def encode_batch(self, X):
        whitened = (X - self.whiten_mean) @ self.whiten_transform
        projected = whitened @ self.projection
        sdrs = np.zeros((X.shape[0], self.sdr_dim), dtype=np.uint8)
        for i in range(X.shape[0]):
            top_idx = np.argpartition(projected[i], -self.num_active)[-self.num_active:]
            sdrs[i, top_idx] = 1
        return sdrs


# ─── Sentence corpus ───

# Diverse sentences covering multiple topics with known similarity structure
SENTENCES = [
    # Technology cluster
    "The new smartphone features a high-resolution camera and fast processor.",
    "Apple released an updated version of its flagship phone with better battery life.",
    "Samsung's latest device includes an improved display and 5G connectivity.",
    "Mobile phone technology has advanced significantly in the past decade.",
    "The tablet market continues to grow as devices become more powerful.",

    # Finance cluster
    "The Federal Reserve raised interest rates by a quarter point.",
    "Stock markets fell sharply after the central bank's announcement.",
    "Investors are concerned about rising inflation and its impact on bonds.",
    "The dollar strengthened against major currencies following the rate hike.",
    "Corporate earnings exceeded analyst expectations for the third quarter.",

    # Nature cluster
    "The forest canopy filters sunlight, creating patterns on the ground below.",
    "Migrating birds travel thousands of miles between breeding and wintering grounds.",
    "The coral reef ecosystem supports an incredible diversity of marine life.",
    "Old-growth trees can live for hundreds of years in undisturbed forests.",
    "The river delta provides essential habitat for fish and waterfowl.",

    # Sports cluster
    "The quarterback threw a perfect spiral for a touchdown in the fourth quarter.",
    "The soccer team won the championship with a dramatic penalty shootout.",
    "The basketball player scored forty points in the playoff game.",
    "Athletes train for years to compete at the Olympic level.",
    "The baseball season begins in spring with teams reporting to training camp.",

    # Food cluster
    "The chef prepared a delicate risotto with wild mushrooms and parmesan.",
    "Fresh herbs from the garden add flavor to any home-cooked meal.",
    "The bakery's sourdough bread has a perfectly crispy crust and chewy interior.",
    "Traditional Japanese ramen features a rich broth with noodles and toppings.",
    "Farm-to-table restaurants emphasize locally sourced seasonal ingredients.",

    # Science cluster
    "The experiment confirmed the existence of a previously theoretical particle.",
    "DNA sequencing technology has become faster and more affordable.",
    "Climate models predict significant warming over the next century.",
    "The telescope captured images of a galaxy twelve billion light years away.",
    "Researchers published findings on a promising new treatment for cancer.",

    # Music cluster
    "The symphony orchestra performed Beethoven's Ninth to a standing ovation.",
    "Jazz musicians improvise melodies over complex harmonic progressions.",
    "The rock band's new album blends electronic sounds with guitar-driven songs.",
    "Classical piano training develops technique and musical interpretation skills.",
    "The concert hall's acoustics were designed for optimal sound distribution.",

    # History cluster
    "The ancient Romans built an extensive network of roads across their empire.",
    "Medieval castles served as both defensive fortifications and noble residences.",
    "The industrial revolution transformed manufacturing and urban development.",
    "Archaeological excavations revealed artifacts from a Bronze Age settlement.",
    "Renaissance artists pioneered new techniques in painting and sculpture.",

    # Travel cluster
    "The winding coastal road offers breathtaking views of the Mediterranean Sea.",
    "Tokyo's blend of ancient temples and modern skyscrapers fascinates visitors.",
    "The overnight train journey through the mountains is a memorable experience.",
    "Remote island destinations offer pristine beaches and crystal-clear water.",
    "Historic European cities attract millions of tourists each year.",

    # Semantically ambiguous / cross-topic
    "The bank of the river was covered in wildflowers during spring.",
    "She deposited her savings at the bank before the holiday weekend.",
    "The pitch was perfect for the championship cricket match.",
    "The startup pitched its idea to venture capital investors.",
    "The plant grew rapidly in the nutrient-rich soil.",
    "The power plant generated electricity for the entire region.",
    "Mercury is the closest planet to the sun.",
    "Mercury in fish can be harmful to human health.",
    "The bass player performed a solo during the concert.",
    "They caught a large bass while fishing in the lake.",
]


def load_sentence_model():
    """Load a sentence embedding model."""
    print("Loading sentence embedding model...")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print(f"  Model: all-MiniLM-L6-v2 (384d embeddings)")
        return model
    except ImportError:
        print("  ERROR: sentence-transformers not installed")
        print("  Run: pip install sentence-transformers")
        raise


def cosine_similarity(a, b):
    """Cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)


def sdr_overlap_score(a, b):
    """Normalized SDR overlap (shared active bits / active bits in a)."""
    active = np.sum(a)
    if active == 0:
        return 0.0
    return np.sum(a & b) / active


def run_experiment():
    print("=" * 70)
    print("Stage 1: SDR Semantic Similarity Preservation")
    print("=" * 70)
    print()

    # ── Load model and encode sentences ──
    model = load_sentence_model()

    print(f"\nEncoding {len(SENTENCES)} sentences...")
    t0 = time.time()
    embeddings = model.encode(SENTENCES, show_progress_bar=False)
    embeddings = embeddings.astype(np.float32)
    print(f"  Embeddings shape: {embeddings.shape} ({time.time()-t0:.1f}s)")

    embed_dim = embeddings.shape[1]

    # ── Test multiple SDR configurations ──
    configs = [
        (2048, 80, "2048d/80active (benchmark default)"),
        (4096, 160, "4096d/160active (2x scale)"),
        (8192, 320, "8192d/320active (4x scale)"),
        (16384, 640, "16384d/640active (8x scale)"),
    ]

    for sdr_dim, num_active, label in configs:
        print(f"\n{'─'*70}")
        print(f"Config: {label}")
        print(f"{'─'*70}")

        # Fit encoder
        encoder = TextSDREncoder(
            input_dim=embed_dim, sdr_dim=sdr_dim,
            num_active=num_active,
            whiten_components=min(embed_dim, 256),
        )
        encoder.fit(embeddings)

        # Encode all sentences to SDRs
        sdrs = encoder.encode_batch(embeddings)

        # ── Compute all pairwise similarities ──
        n = len(SENTENCES)
        cosine_sims = []
        sdr_overlaps = []

        for i in range(n):
            for j in range(i + 1, n):
                cs = cosine_similarity(embeddings[i], embeddings[j])
                so = sdr_overlap_score(sdrs[i], sdrs[j])
                cosine_sims.append(cs)
                sdr_overlaps.append(so)

        cosine_sims = np.array(cosine_sims)
        sdr_overlaps = np.array(sdr_overlaps)

        # ── Correlation ──
        correlation = np.corrcoef(cosine_sims, sdr_overlaps)[0, 1]

        # ── Rank correlation (Spearman) ──
        try:
            from scipy.stats import spearmanr
            spearman_r, spearman_p = spearmanr(cosine_sims, sdr_overlaps)
        except ImportError:
            # Manual Spearman if scipy not available
            rank_cs = np.argsort(np.argsort(cosine_sims)).astype(float)
            rank_so = np.argsort(np.argsort(sdr_overlaps)).astype(float)
            spearman_r = np.corrcoef(rank_cs, rank_so)[0, 1]

        print(f"\n  Pearson correlation:  {correlation:.4f}")
        print(f"  Spearman correlation: {spearman_r:.4f}")
        print(f"  Pairs measured:       {len(cosine_sims)}")
        print(f"  SDR overlap range:    [{sdr_overlaps.min():.3f}, {sdr_overlaps.max():.3f}]")
        print(f"  Cosine sim range:     [{cosine_sims.min():.3f}, {cosine_sims.max():.3f}]")

        # ── Binned analysis: group by cosine similarity bands ──
        print(f"\n  Binned analysis (cosine sim → mean SDR overlap):")
        bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
        for lo, hi in bins:
            mask = (cosine_sims >= lo) & (cosine_sims < hi)
            if np.any(mask):
                mean_ov = sdr_overlaps[mask].mean()
                count = mask.sum()
                print(f"    cosine [{lo:.1f}, {hi:.1f}): "
                      f"mean SDR overlap = {mean_ov:.3f} "
                      f"({count} pairs)")

        # ── Topic cluster analysis ──
        topic_names = [
            "Technology", "Finance", "Nature", "Sports", "Food",
            "Science", "Music", "History", "Travel"
        ]
        # First 45 sentences are 9 topics × 5 sentences each
        # Last 10 are ambiguous cross-topic pairs
        print(f"\n  Within-topic vs between-topic SDR overlap:")
        within_overlaps = []
        between_overlaps = []

        for t in range(9):  # 9 topics
            for i in range(5):
                for j in range(i + 1, 5):
                    idx_i = t * 5 + i
                    idx_j = t * 5 + j
                    within_overlaps.append(
                        sdr_overlap_score(sdrs[idx_i], sdrs[idx_j]))

        for t1 in range(9):
            for t2 in range(t1 + 1, 9):
                # Sample a few cross-topic pairs
                for i in range(3):
                    for j in range(3):
                        idx_i = t1 * 5 + i
                        idx_j = t2 * 5 + j
                        between_overlaps.append(
                            sdr_overlap_score(sdrs[idx_i], sdrs[idx_j]))

        within_mean = np.mean(within_overlaps)
        between_mean = np.mean(between_overlaps)
        separation = within_mean / (between_mean + 1e-10)

        print(f"    Within-topic mean:  {within_mean:.4f} ({len(within_overlaps)} pairs)")
        print(f"    Between-topic mean: {between_mean:.4f} ({len(between_overlaps)} pairs)")
        print(f"    Separation ratio:   {separation:.2f}x")

        # ── Ambiguous word test ──
        print(f"\n  Ambiguous word disambiguation:")
        ambig_pairs = [
            (45, 46, "bank (river) vs bank (finance)"),
            (47, 48, "pitch (cricket) vs pitch (startup)"),
            (49, 50, "plant (botanical) vs plant (power)"),
            (51, 52, "Mercury (planet) vs Mercury (element)"),
            (53, 54, "bass (music) vs bass (fish)"),
        ]
        for idx_a, idx_b, desc in ambig_pairs:
            cs = cosine_similarity(embeddings[idx_a], embeddings[idx_b])
            so = sdr_overlap_score(sdrs[idx_a], sdrs[idx_b])
            print(f"    {desc}")
            print(f"      Cosine: {cs:.3f}  SDR overlap: {so:.3f}")

    # ── Summary ──
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print()
    print("The experiment answers: does SDR encoding preserve semantic structure?")
    print()
    print("Key metrics to evaluate:")
    print("  - Pearson/Spearman > 0.7: strong preservation → proceed to Stage 2")
    print("  - Pearson/Spearman 0.4-0.7: moderate → encoder needs improvement")
    print("  - Pearson/Spearman < 0.4: weak → fundamental encoder problem")
    print()
    print("  - Separation ratio > 2.0: topics are distinguishable in SDR space")
    print("  - Separation ratio < 1.5: topic structure is lost")
    print()
    print("  - Ambiguous words with LOW overlap: SDR captures different meanings")
    print("  - Ambiguous words with HIGH overlap: meanings are conflated")

    # ── Plot ──
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # Plot 1: scatter of cosine vs SDR overlap (last config)
        ax = axes[0]
        ax.scatter(cosine_sims, sdr_overlaps, alpha=0.15, s=8, color='tab:blue')
        ax.set_xlabel("Cosine similarity (embedding space)")
        ax.set_ylabel("SDR overlap (normalized)")
        ax.set_title(f"Similarity preservation (r={correlation:.3f})")
        ax.grid(True, alpha=0.3)

        # Add trend line
        z = np.polyfit(cosine_sims, sdr_overlaps, 1)
        p = np.poly1d(z)
        x_line = np.linspace(cosine_sims.min(), cosine_sims.max(), 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2, alpha=0.7)

        # Plot 2: within vs between topic distributions
        ax = axes[1]
        ax.hist(within_overlaps, bins=20, alpha=0.6, label='Within-topic',
                color='tab:blue', density=True)
        ax.hist(between_overlaps, bins=20, alpha=0.6, label='Between-topic',
                color='tab:orange', density=True)
        ax.set_xlabel("SDR overlap")
        ax.set_ylabel("Density")
        ax.set_title(f"Topic separation ({separation:.1f}x ratio)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 3: ambiguous word overlaps
        ax = axes[2]
        labels = ["bank", "pitch", "plant", "Mercury", "bass"]
        cosines = []
        overlaps = []
        for idx_a, idx_b, _ in ambig_pairs:
            cosines.append(cosine_similarity(embeddings[idx_a], embeddings[idx_b]))
            overlaps.append(sdr_overlap_score(sdrs[idx_a], sdrs[idx_b]))

        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w/2, cosines, w, label='Cosine sim', color='tab:blue')
        ax.bar(x + w/2, overlaps, w, label='SDR overlap', color='tab:orange')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Similarity")
        ax.set_title("Ambiguous word disambiguation")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig("results/sdr_text_similarity.png", dpi=150,
                    bbox_inches='tight')
        print(f"\nPlot saved to results/sdr_text_similarity.png")
        plt.close()
    except Exception as e:
        print(f"\nPlot skipped: {e}")


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    run_experiment()
