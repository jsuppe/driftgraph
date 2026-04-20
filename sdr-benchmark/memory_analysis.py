"""
Memory Efficiency Analysis
============================
Honest byte-level comparison of storage requirements (weakness #7).
Node count alone is misleading — each graph node carries more
metadata than a stored KNN sample.
"""

import numpy as np
import sys


def compute_memory_footprint(
    num_nodes: int,
    num_edges: int,
    sdr_dim: int = 2048,
    num_knn_samples: int = 0,
    num_ewc_protos: int = 0,
):
    """
    Compute actual memory in bytes for each system.

    Graph node stores:
      - sdr: uint8 array [sdr_dim] = sdr_dim bytes
      - bit_importance: float32 array [sdr_dim] = sdr_dim * 4 bytes
      - scalars (hit_count, timestamps, threshold, etc.): ~64 bytes
      - label, parent_id: ~16 bytes

    Graph edge stores:
      - two node IDs + weight: ~24 bytes

    KNN sample stores:
      - sdr: uint8 array [sdr_dim] = sdr_dim bytes
      - label: 8 bytes

    EWC prototype stores:
      - sdr: uint8 array [sdr_dim] = sdr_dim bytes
      - importance: float32 array [sdr_dim] = sdr_dim * 4 bytes
      - label: 8 bytes
    """
    # Graph memory
    node_bytes = sdr_dim + (sdr_dim * 4) + 64 + 16  # sdr + importance + metadata
    edge_bytes = 24
    # Inverted index overhead: ~sdr_dim * avg_entries * 8 bytes (set of int64)
    # Rough estimate: num_nodes * num_active * 8 bytes
    num_active = 80  # typical
    index_bytes = num_nodes * num_active * 8
    graph_total = (num_nodes * node_bytes) + (num_edges * edge_bytes) + index_bytes

    # KNN
    knn_sample_bytes = sdr_dim + 8
    knn_total = num_knn_samples * knn_sample_bytes

    # EWC
    ewc_proto_bytes = sdr_dim + (sdr_dim * 4) + 8
    ewc_total = num_ewc_protos * ewc_proto_bytes

    return {
        "graph": {
            "nodes": num_nodes,
            "edges": num_edges,
            "bytes_per_node": node_bytes,
            "bytes_per_edge": edge_bytes,
            "index_bytes": index_bytes,
            "total_bytes": graph_total,
            "total_mb": graph_total / (1024 * 1024),
        },
        "knn": {
            "samples": num_knn_samples,
            "bytes_per_sample": knn_sample_bytes,
            "total_bytes": knn_total,
            "total_mb": knn_total / (1024 * 1024),
        },
        "ewc": {
            "prototypes": num_ewc_protos,
            "bytes_per_proto": ewc_proto_bytes,
            "total_bytes": ewc_total,
            "total_mb": ewc_total / (1024 * 1024),
        },
    }


def print_analysis(num_nodes, num_edges, num_knn, num_ewc, sdr_dim=2048):
    """Print formatted memory comparison."""
    r = compute_memory_footprint(num_nodes, num_edges, sdr_dim, num_knn, num_ewc)

    print(f"\nMemory Footprint Analysis (SDR dim={sdr_dim})")
    print("=" * 60)

    for name, data in r.items():
        print(f"\n  {name.upper()}:")
        for k, v in data.items():
            if k == "total_mb":
                print(f"    {k}: {v:.2f} MB")
            elif k == "total_bytes":
                print(f"    {k}: {v:,}")
            else:
                print(f"    {k}: {v:,}")

    # Ratios
    print(f"\n  Compression ratios:")
    print(f"    Graph / KNN (bytes):  {r['graph']['total_bytes'] / r['knn']['total_bytes']:.2f}x "
          f"({'smaller' if r['graph']['total_bytes'] < r['knn']['total_bytes'] else 'LARGER'})")
    print(f"    Graph / EWC (bytes):  {r['graph']['total_bytes'] / r['ewc']['total_bytes']:.2f}x "
          f"({'smaller' if r['graph']['total_bytes'] < r['ewc']['total_bytes'] else 'LARGER'})")
    print(f"    Graph / KNN (count):  {num_knn / num_nodes:.1f}x fewer units")

    # The honest story
    print(f"\n  Key insight:")
    if r['graph']['total_bytes'] > r['knn']['total_bytes']:
        print(f"    Graph uses MORE memory per unit than KNN due to importance")
        print(f"    vectors and index overhead. The value of the graph is NOT")
        print(f"    raw compression — it's that fewer nodes can represent the")
        print(f"    same knowledge via structure and refinement.")
    else:
        print(f"    Graph achieves genuine byte-level compression.")

    # Break-even analysis
    # At what node count does graph become cheaper than KNN?
    node_cost = sdr_dim + sdr_dim * 4 + 80  # per node
    knn_cost = sdr_dim + 8                   # per sample
    # graph_total = N * node_cost + E * 24 + N * 80 * 8
    # knn_total = M * knn_cost
    # Break even when graph_total < knn_total
    # N * (node_cost + 640) + E * 24 < M * knn_cost
    effective_node_cost = node_cost + 80 * 8  # including index
    ratio_needed = effective_node_cost / knn_cost
    print(f"\n  Break-even: graph is cheaper when it stores")
    print(f"    < {1/ratio_needed:.1%} as many nodes as KNN has samples")
    print(f"    (i.e., {ratio_needed:.1f}x compression in node count)")


if __name__ == "__main__":
    # Typical small experiment (digits dataset)
    print("── Small experiment (10 classes, ~1200 samples) ──")
    print_analysis(num_nodes=560, num_edges=1700, num_knn=1200, num_ewc=150)

    # Projected CIFAR-100
    print("\n\n── Projected CIFAR-100 (100 classes, ~50000 samples) ──")
    print_analysis(num_nodes=5000, num_edges=20000, num_knn=50000, num_ewc=2000)

    # At scale
    print("\n\n── At scale (1000 classes, ~500000 samples) ──")
    print_analysis(num_nodes=20000, num_edges=100000, num_knn=500000, num_ewc=20000)
