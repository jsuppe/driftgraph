#!/usr/bin/env python3
"""
Distributed SDR Graph — Phase A Experiment
============================================
Tests multi-region graph with thalamic routing and myelination
tracking on Split-CIFAR-100.

Simulates distribution on a single machine by partitioning the
graph into K regions and tracking what would be network calls.

Usage:
    python test_distributed.py                  # 4 regions, 10 tasks
    python test_distributed.py --regions 8      # 8 regions
    python test_distributed.py --tasks 20       # full benchmark
"""

import argparse
import time
import numpy as np
from collections import defaultdict
from pathlib import Path

from encoder import ContrastiveSDREncoder
from graph_memory import SDRGraphMemory


# ─── Thalamic Router ───

class ThalamicRouter:
    """
    Routes queries to the correct graph region using a small, fast
    SDR routing graph. Learns from experience which patterns belong
    to which regions.
    
    Implements the reticular nucleus as a suppression mechanism:
    when one region is highly active, others are suppressed.
    """

    def __init__(self, num_regions, sdr_dim=2048, router_dim=512,
                 router_active=20):
        self.num_regions = num_regions
        self.sdr_dim = sdr_dim
        self.router_dim = router_dim
        self.router_active = router_active

        # Compact projection for fast routing decisions
        rng = np.random.default_rng(99)
        self.projection = rng.standard_normal(
            (sdr_dim, router_dim)).astype(np.float32)
        norms = np.linalg.norm(self.projection, axis=0, keepdims=True)
        self.projection /= (norms + 1e-8)

        # Per-region routing prototypes (simple, fast)
        # Each region accumulates centroid SDRs
        self.region_centroids = {}  # region_id → list of (route_sdr, count)

        # Reticular nucleus: suppression thresholds
        self.thresholds = np.zeros(num_regions)
        self.activity = np.zeros(num_regions)

        # Stats
        self.stats = {
            'total_queries': 0,
            'correct_routes': 0,
            'regions_queried': [],
            'routing_times': [],
        }

    def _to_route_sdr(self, full_sdr):
        """Project full SDR to compact routing SDR."""
        projected = full_sdr.astype(np.float32) @ self.projection
        route_sdr = np.zeros(self.router_dim, dtype=np.uint8)
        top_k = np.argpartition(projected, -self.router_active)[-self.router_active:]
        route_sdr[top_k] = 1
        return route_sdr

    def learn_routing(self, sdr, region_id):
        """Learn that this pattern belongs in this region."""
        route_sdr = self._to_route_sdr(sdr)
        if region_id not in self.region_centroids:
            self.region_centroids[region_id] = []

        protos = self.region_centroids[region_id]

        # Find best matching prototype in this region
        best_score = -1
        best_idx = -1
        for i, (proto, count) in enumerate(protos):
            score = np.sum(route_sdr & proto) / max(np.sum(route_sdr), 1)
            if score > best_score:
                best_score = score
                best_idx = i

        if best_score > 0.4 and best_idx >= 0:
            # Update existing prototype (running average via OR with decay)
            proto, count = protos[best_idx]
            protos[best_idx] = (proto | route_sdr, count + 1)
        elif len(protos) < 50:  # max prototypes per region
            protos.append((route_sdr.copy(), 1))

    def route(self, sdr, max_regions=2):
        """Decide which regions to query."""
        t0 = time.time()
        route_sdr = self._to_route_sdr(sdr)

        # Score each region
        region_scores = np.zeros(self.num_regions)
        for rid, protos in self.region_centroids.items():
            for proto, count in protos:
                score = np.sum(route_sdr & proto) / max(np.sum(route_sdr), 1)
                # Weight by how many patterns this prototype represents
                region_scores[rid] = max(region_scores[rid],
                                         score * np.log1p(count))

        # Apply reticular suppression
        region_scores -= self.thresholds

        # Top-K regions with positive scores
        candidates = np.argsort(region_scores)[::-1]
        result = []
        for r in candidates[:max_regions]:
            if region_scores[r] > 0:
                result.append(int(r))

        # Fallback: if router has no idea, query all
        if not result:
            result = list(range(self.num_regions))

        elapsed = time.time() - t0
        self.stats['routing_times'].append(elapsed)
        self.stats['regions_queried'].append(len(result))

        return result

    def record_result(self, predicted_regions, correct_region):
        """Track routing accuracy."""
        self.stats['total_queries'] += 1
        if correct_region in predicted_regions:
            self.stats['correct_routes'] += 1

        # Update reticular suppression
        self.activity *= 0.99
        self.activity[correct_region] += 1.0
        max_activity = np.max(self.activity)
        if max_activity > 0:
            for r in range(self.num_regions):
                if self.activity[r] < max_activity * 0.3:
                    self.thresholds[r] = min(0.3,
                        self.thresholds[r] + 0.002)
                else:
                    self.thresholds[r] = max(0.0,
                        self.thresholds[r] - 0.001)

    def get_stats(self):
        total = self.stats['total_queries']
        if total == 0:
            return {}
        return {
            'routing_accuracy': self.stats['correct_routes'] / total,
            'avg_regions_queried': np.mean(self.stats['regions_queried']),
            'queries_saved_pct': 1.0 - np.mean(self.stats['regions_queried']) / self.num_regions,
            'avg_routing_time_ms': np.mean(self.stats['routing_times']) * 1000,
            'total_queries': total,
        }


# ─── Myelination Tracker ───

class MyelinationTracker:
    """
    Tracks cross-region access patterns. Identifies nodes that are
    frequently accessed from regions other than their home region.
    Recommends migrations (progressive replication).
    """

    def __init__(self, num_regions):
        self.num_regions = num_regions
        self.cross_traffic = np.zeros((num_regions, num_regions), dtype=int)
        # node_id → {region_id: access_count}
        self.node_access = defaultdict(lambda: defaultdict(int))
        self.query_log = []  # (region_queried, home_region_of_result)

    def record_query(self, query_region, result_region, node_id=None):
        """A query from query_region was answered by result_region."""
        self.cross_traffic[query_region, result_region] += 1
        if node_id is not None:
            self.node_access[node_id][query_region] += 1
        self.query_log.append((query_region, result_region))

    def get_cross_region_pct(self):
        """What % of queries go to a different region than expected?"""
        if not self.query_log:
            return 0.0
        cross = sum(1 for q, r in self.query_log if q != r)
        return cross / len(self.query_log)

    def recommend_migrations(self, top_k=20):
        """Find nodes that should be replicated to another region."""
        candidates = []
        for node_id, accesses in self.node_access.items():
            if len(accesses) < 2:
                continue
            home = max(accesses, key=accesses.get)
            home_count = accesses[home]
            for region, count in accesses.items():
                if region != home and count > max(3, home_count * 0.2):
                    candidates.append({
                        'node_id': node_id,
                        'home_region': home,
                        'target_region': region,
                        'home_accesses': home_count,
                        'target_accesses': count,
                        'benefit': count / (home_count + count),
                    })
        candidates.sort(key=lambda c: c['benefit'], reverse=True)
        return candidates[:top_k]

    def get_summary(self):
        total = sum(sum(row) for row in self.cross_traffic)
        if total == 0:
            return {}
        diag = sum(self.cross_traffic[i, i] for i in range(self.num_regions))
        return {
            'total_accesses': int(total),
            'same_region_pct': diag / total,
            'cross_region_pct': 1.0 - diag / total,
            'migration_candidates': len(self.recommend_migrations()),
            'traffic_matrix': self.cross_traffic.tolist(),
        }


# ─── Distributed SDR Graph ───

class DistributedSDRGraph:
    """
    Multi-region SDR graph with thalamic routing and myelination tracking.
    Simulates distribution on a single machine.
    """

    def __init__(self, num_regions=4, sdr_dim=2048, **graph_kwargs):
        self.num_regions = num_regions
        self.sdr_dim = sdr_dim
        self.regions = []
        for i in range(num_regions):
            self.regions.append(SDRGraphMemory(
                sdr_dim=sdr_dim, **graph_kwargs))
        self.router = ThalamicRouter(num_regions, sdr_dim)
        self.myelin = MyelinationTracker(num_regions)

        # Class → region assignment
        self.class_to_region = {}

    def assign_class_to_region(self, cls, region_id):
        """Assign a class to a specific region."""
        self.class_to_region[cls] = region_id

    def learn(self, sdr, label):
        """Learn a pattern, storing it in the appropriate region."""
        region_id = self.class_to_region.get(label, label % self.num_regions)
        self.regions[region_id].learn(sdr, label)
        self.router.learn_routing(sdr, region_id)

    def classify_broadcast(self, sdr):
        """Baseline: query ALL regions, take best answer."""
        best_label = None
        best_score = -1

        for rid, region in enumerate(self.regions):
            if region.num_nodes == 0:
                continue
            nearest = region._find_nearest(sdr, k=5)
            if nearest:
                # Aggregate votes
                votes = defaultdict(float)
                for nid, score in nearest:
                    node = region.nodes[nid]
                    if node.label is not None:
                        votes[node.label] += score * np.log1p(node.hit_count)
                if votes:
                    top_label = max(votes, key=votes.get)
                    top_score = votes[top_label]
                    if top_score > best_score:
                        best_score = top_score
                        best_label = top_label

        return best_label

    def classify_routed(self, sdr, max_regions=2):
        """Routed: query only the regions the router selects."""
        target_regions = self.router.route(sdr, max_regions=max_regions)

        best_label = None
        best_score = -1
        answering_region = None

        for rid in target_regions:
            region = self.regions[rid]
            if region.num_nodes == 0:
                continue
            nearest = region._find_nearest(sdr, k=5)
            if nearest:
                votes = defaultdict(float)
                for nid, score in nearest:
                    node = region.nodes[nid]
                    if node.label is not None:
                        votes[node.label] += score * np.log1p(node.hit_count)
                if votes:
                    top_label = max(votes, key=votes.get)
                    top_score = votes[top_label]
                    if top_score > best_score:
                        best_score = top_score
                        best_label = top_label
                        answering_region = rid

        # Record for myelination tracking
        if best_label is not None and answering_region is not None:
            correct_region = self.class_to_region.get(best_label,
                                                      best_label % self.num_regions)
            self.router.record_result(target_regions, correct_region)
            self.myelin.record_query(target_regions[0], answering_region)

        return best_label

    @property
    def total_nodes(self):
        return sum(r.num_nodes for r in self.regions)


# ─── Experiment ───

def load_cifar_features():
    from run_benchmark import load_cifar100, FeatureExtractor
    X_train, y_train, X_test, y_test = load_cifar100()
    extractor = FeatureExtractor(device="auto")
    train_feats, y_train = extractor.extract_and_cache(
        X_train, y_train, "data/train_features.npz")
    test_feats, y_test = extractor.extract_and_cache(
        X_test, y_test, "data/test_features.npz")
    return train_feats, test_feats, y_train, y_test


def run_experiment(args):
    print("=" * 70)
    print("Distributed SDR Graph — Multi-Region + Thalamic Router")
    print("=" * 70)

    K = args.regions
    num_tasks = args.tasks
    samples = args.samples

    # Load data
    train_feats, test_feats, y_train, y_test = load_cifar_features()
    print(f"Data: {len(train_feats)} train, {len(test_feats)} test")

    # Build task order
    from run_benchmark import make_split_tasks
    tasks = make_split_tasks(100, 5, seed=42)[:num_tasks]
    all_classes = [c for task in tasks for c in task]
    print(f"Tasks: {num_tasks}, classes: {len(all_classes)}, regions: {K}")

    # Encoder
    encoder = ContrastiveSDREncoder(
        input_dim=512, sdr_dim=2048, num_active=80,
        whiten_components=256, contrastive_lr=0.0)
    fit_idx = np.random.default_rng(42).choice(len(train_feats), 2000, replace=False)
    encoder.fit(train_feats[fit_idx])

    # Assign classes to regions (round-robin by task)
    class_to_region = {}
    for task_idx, task_classes in enumerate(tasks):
        region = task_idx % K
        for cls in task_classes:
            class_to_region[cls] = region

    # Build distributed graph
    dist_graph = DistributedSDRGraph(
        num_regions=K, sdr_dim=2048,
        match_threshold=0.20, novelty_threshold=0.30,
        learning_rate=0.005, max_neighbors=10,
        spawn_connect_k=5, importance_decay=0.9995,
        confusion_penalty=0.03, prune_after=50000,
    )
    for cls, region in class_to_region.items():
        dist_graph.assign_class_to_region(cls, region)

    # Also build monolithic graph for comparison
    mono_graph = SDRGraphMemory(
        sdr_dim=2048, match_threshold=0.20, novelty_threshold=0.30,
        learning_rate=0.005, max_neighbors=10, spawn_connect_k=5,
        importance_decay=0.9995, confusion_penalty=0.03, prune_after=50000,
    )

    # Pre-encode test
    test_sdrs = {}
    for cls in all_classes:
        mask = y_test == cls
        if np.any(mask):
            test_sdrs[cls] = encoder.encode_batch(test_feats[mask])

    # Train
    print(f"\nTraining...")
    for task_idx, task_classes in enumerate(tasks):
        t0 = time.time()
        mask = np.isin(y_train, task_classes)
        feats = train_feats[mask]
        labels = y_train[mask]
        if samples and samples < len(feats):
            idx = np.random.default_rng(task_idx).choice(
                len(feats), samples, replace=False)
            feats, labels = feats[idx], labels[idx]
        order = np.random.default_rng(task_idx).permutation(len(feats))
        feats, labels = feats[order], labels[order]

        for i in range(len(feats)):
            sdr = encoder.encode(feats[i])
            label = int(labels[i])
            dist_graph.learn(sdr, label)
            mono_graph.learn(sdr, label)

        elapsed = time.time() - t0
        print(f"  Task {task_idx+1}/{num_tasks}: "
              f"{len(feats)} samples, {elapsed:.1f}s, "
              f"dist={dist_graph.total_nodes} nodes, "
              f"mono={mono_graph.num_nodes} nodes")

    # Evaluate
    print(f"\nEvaluating...")
    mono_correct = 0
    broadcast_correct = 0
    routed_correct = 0
    routed_2_correct = 0
    total = 0

    for cls in all_classes:
        if cls not in test_sdrs:
            continue
        for sdr in test_sdrs[cls]:
            total += 1

            # Monolithic
            pred = mono_graph.classify(sdr)
            if pred == cls:
                mono_correct += 1

            # Broadcast (all regions)
            pred = dist_graph.classify_broadcast(sdr)
            if pred == cls:
                broadcast_correct += 1

            # Routed (top-1 region)
            pred = dist_graph.classify_routed(sdr, max_regions=1)
            if pred == cls:
                routed_correct += 1

            # Routed (top-2 regions)
            pred = dist_graph.classify_routed(sdr, max_regions=2)
            if pred == cls:
                routed_2_correct += 1

    # Results
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")

    print(f"\n  Classification accuracy ({total} test samples):")
    print(f"    Monolithic graph:     {mono_correct/total:.1%}")
    print(f"    Distributed broadcast:{broadcast_correct/total:.1%}")
    print(f"    Routed (top-1):       {routed_correct/total:.1%}")
    print(f"    Routed (top-2):       {routed_2_correct/total:.1%}")

    print(f"\n  Storage:")
    print(f"    Monolithic: {mono_graph.num_nodes} nodes")
    print(f"    Distributed: {dist_graph.total_nodes} nodes across {K} regions")
    for i, region in enumerate(dist_graph.regions):
        print(f"      Region {i}: {region.num_nodes} nodes")

    # Router stats
    rstats = dist_graph.router.get_stats()
    if rstats:
        print(f"\n  Thalamic Router:")
        print(f"    Routing accuracy:     {rstats['routing_accuracy']:.1%}")
        print(f"    Avg regions queried:  {rstats['avg_regions_queried']:.2f} / {K}")
        print(f"    Queries saved:        {rstats['queries_saved_pct']:.1%}")
        print(f"    Routing time:         {rstats['avg_routing_time_ms']:.3f} ms")

    # Myelination stats
    mstats = dist_graph.myelin.get_summary()
    if mstats:
        print(f"\n  Myelination Analysis:")
        print(f"    Same-region queries:  {mstats['same_region_pct']:.1%}")
        print(f"    Cross-region queries: {mstats['cross_region_pct']:.1%}")
        print(f"    Migration candidates: {mstats['migration_candidates']}")

        migrations = dist_graph.myelin.recommend_migrations(top_k=10)
        if migrations:
            print(f"\n    Top migration candidates:")
            for m in migrations[:5]:
                print(f"      Node {m['node_id']}: "
                      f"region {m['home_region']}→{m['target_region']} "
                      f"({m['target_accesses']} cross-accesses, "
                      f"benefit={m['benefit']:.2f})")

    # Key question answers
    print(f"\n{'='*70}")
    print("KEY FINDINGS")
    print(f"{'='*70}")

    if rstats:
        if rstats['routing_accuracy'] > 0.9:
            print(f"  Router: STRONG — {rstats['routing_accuracy']:.0%} accuracy, "
                  f"saves {rstats['queries_saved_pct']:.0%} of queries")
        elif rstats['routing_accuracy'] > 0.7:
            print(f"  Router: MODERATE — {rstats['routing_accuracy']:.0%} accuracy, "
                  f"needs improvement")
        else:
            print(f"  Router: WEAK — {rstats['routing_accuracy']:.0%} accuracy, "
                  f"routing approach needs rethinking")

    broadcast_vs_mono = broadcast_correct / max(mono_correct, 1)
    if broadcast_vs_mono > 0.95:
        print(f"  Multi-region: VIABLE — broadcast accuracy matches monolithic")
    else:
        print(f"  Multi-region: DEGRADED — broadcast at {broadcast_vs_mono:.0%} of monolithic")

    if mstats and mstats['cross_region_pct'] > 0.1:
        print(f"  Myelination: NEEDED — {mstats['cross_region_pct']:.0%} cross-region traffic")
    else:
        print(f"  Myelination: LOW PRIORITY — minimal cross-region traffic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Distributed SDR Graph — Multi-Region Experiment")
    parser.add_argument("--regions", type=int, default=4)
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--device", default="auto")
    run_experiment(parser.parse_args())
