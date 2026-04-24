"""
SDR Inverted Index
===================
Replaces the O(N) linear scan in _find_nearest with an
inverted index that exploits SDR sparsity for O(k) lookup
where k = num_active_bits × avg_nodes_per_bit.

For a graph with 50,000 nodes, 2048-bit SDRs, and 80 active bits:
  - Linear scan: 50,000 overlap computations per query
  - Inverted index: ~80 × (50000×80/2048) ≈ 80 × 1953 = ~156k set ops
    BUT these are just counter increments, not full vector ops.
    In practice this is 10-50x faster than the linear scan.

For even larger graphs, this can be further accelerated with:
  - Locality-sensitive hashing (LSH) on the SDR bit positions
  - Approximate methods that sample a subset of active bits
  - GPU-accelerated bitwise operations via CuPy
"""

import numpy as np
from collections import defaultdict
from typing import Optional


# uint8 popcount: numpy 2.0+ has a native element-wise version; older
# numpy falls back to a 256-entry lookup table (slightly slower but
# still vectorized).
if hasattr(np, "bitwise_count"):
    _popcount = np.bitwise_count
else:  # pragma: no cover
    _POP_TABLE = np.array(
        [bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _popcount(arr):
        return _POP_TABLE[arr]


class SDRInvertedIndex:
    """
    Bit-packed similarity index over binary SDRs.

    Storage: an (N, bytes_per_row) uint8 matrix where each row holds a
    node's SDR packed 8 bits per byte. For sdr_dim=2048 that's 256 bytes
    per row — 8× smaller than a 1-byte-per-bit layout, so at N=360k the
    whole index is ~90 MB and fits in L3 cache on modern CPUs.

    Query: bitwise-AND the packed query vector into every row, then
    popcount + sum per row to get overlap counts. numpy's
    `bitwise_count` (or a 256-entry lookup-table fallback) handles the
    popcount in one vectorized call.

    Rationale: the original dict-based inverted index did ~k_active ×
    avg_nodes_per_bit Python dict increments per query (~1–2M at V3b
    scale), which is memory-scatter-heavy and grows with N due to
    cache misses. Bit-packed popcount is sequential-memory and
    cache-resident; scales roughly linearly with N but with a much
    lower constant and dramatically better cache behaviour.

    Removals use swap-and-shrink into the last row; the matrix grows
    by doubling when capacity is reached.

    Public API (same as the previous dict version):
        add(node_id, sdr)
        remove(node_id, sdr)
        update(node_id, old_sdr, new_sdr)
        query(sdr, k, min_overlap) -> [(node_id, score), ...]
    """

    def __init__(self, sdr_dim: int = 2048, initial_capacity: int = 16384):
        self.sdr_dim = sdr_dim
        self.bytes_per_row = (sdr_dim + 7) // 8
        self.matrix = np.zeros(
            (initial_capacity, self.bytes_per_row), dtype=np.uint8)
        self.node_id_to_row: dict[int, int] = {}
        self.row_to_node_id: list[int] = []
        self.node_active_counts: dict[int, int] = {}
        self.n = 0

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------

    def _pack(self, sdr: np.ndarray) -> np.ndarray:
        """Pack a length-sdr_dim 0/1 uint8 array into bytes_per_row bytes."""
        # np.packbits uses big-endian bit order; consistent use is all
        # that matters (storage and queries use the same function).
        return np.packbits(sdr)

    def _ensure_capacity(self, target: int):
        if target <= self.matrix.shape[0]:
            return
        new_cap = self.matrix.shape[0]
        while new_cap < target:
            new_cap *= 2
        new_mat = np.zeros((new_cap, self.bytes_per_row), dtype=np.uint8)
        new_mat[:self.n] = self.matrix[:self.n]
        self.matrix = new_mat

    # ------------------------------------------------------------------
    #  Public mutation API
    # ------------------------------------------------------------------

    def add(self, node_id: int, sdr: np.ndarray):
        self._ensure_capacity(self.n + 1)
        self.matrix[self.n] = self._pack(sdr)
        self.node_id_to_row[node_id] = self.n
        self.row_to_node_id.append(node_id)
        self.node_active_counts[node_id] = int(np.sum(sdr))
        self.n += 1

    def remove(self, node_id: int, sdr: np.ndarray):
        row = self.node_id_to_row.pop(node_id, None)
        if row is None:
            return
        last = self.n - 1
        if row != last:
            last_id = self.row_to_node_id[last]
            self.matrix[row] = self.matrix[last]
            self.node_id_to_row[last_id] = row
            self.row_to_node_id[row] = last_id
        self.matrix[last] = 0
        self.row_to_node_id.pop()
        self.node_active_counts.pop(node_id, None)
        self.n -= 1

    def update(self, node_id: int, old_sdr: np.ndarray, new_sdr: np.ndarray):
        row = self.node_id_to_row.get(node_id)
        if row is None:
            self.add(node_id, new_sdr)
            return
        self.matrix[row] = self._pack(new_sdr)
        self.node_active_counts[node_id] = int(np.sum(new_sdr))

    # ------------------------------------------------------------------
    #  Query
    # ------------------------------------------------------------------

    def query(self, sdr: np.ndarray, k: int = 10,
              min_overlap: int = 1) -> list[tuple[int, float]]:
        """
        Return up to k (node_id, score) pairs sorted by score descending,
        where score = overlap_count / query_active_count, filtering out
        rows with overlap below min_overlap.
        """
        if self.n == 0:
            return []
        query_active = int(np.sum(sdr))
        if query_active == 0:
            return []
        q = self._pack(sdr)
        # Bitwise AND each row with the query, then popcount every byte
        # and sum along the row to get the total overlap count.
        and_rows = self.matrix[:self.n] & q
        overlaps = _popcount(and_rows).sum(axis=1, dtype=np.int32)
        mask = overlaps >= min_overlap
        cand_rows = np.where(mask)[0]
        if cand_rows.size == 0:
            return []
        cand_overlaps = overlaps[cand_rows]
        if cand_rows.size > k:
            top_k = np.argpartition(cand_overlaps, -k)[-k:]
            top_k = top_k[np.argsort(-cand_overlaps[top_k])]
        else:
            top_k = np.argsort(-cand_overlaps)
        return [
            (self.row_to_node_id[int(cand_rows[i])],
             float(cand_overlaps[i]) / query_active)
            for i in top_k
        ]

    # ------------------------------------------------------------------
    #  Miscellaneous
    # ------------------------------------------------------------------

    def __len__(self):
        return self.n

    def stats(self) -> dict:
        if self.n == 0:
            return {
                "total_nodes": 0,
                "bits_used": 0,
                "bits_total": self.sdr_dim,
                "avg_nodes_per_bit": 0,
                "max_nodes_per_bit": 0,
                "matrix_capacity": self.matrix.shape[0],
                "matrix_mb": self.matrix.nbytes / (1024 * 1024),
            }
        # Count per-bit occupancy by unpacking a column-wise summary.
        # This is O(n × sdr_dim) so should only be called occasionally.
        unpacked_sum = np.unpackbits(
            self.matrix[:self.n], axis=1).sum(axis=0)[:self.sdr_dim]
        return {
            "total_nodes": self.n,
            "bits_used": int((unpacked_sum > 0).sum()),
            "bits_total": self.sdr_dim,
            "avg_nodes_per_bit": float(unpacked_sum.mean()),
            "max_nodes_per_bit": int(unpacked_sum.max()),
            "matrix_capacity": self.matrix.shape[0],
            "matrix_mb": self.matrix.nbytes / (1024 * 1024),
        }


# =============================================================================
# Benchmark: inverted index vs linear scan
# =============================================================================

def benchmark_lookup(num_nodes: int = 10000, sdr_dim: int = 2048,
                     num_active: int = 80, num_queries: int = 100):
    """Compare lookup speed: linear scan vs inverted index."""
    import time

    rng = np.random.default_rng(42)
    print(f"\nBenchmark: {num_nodes} nodes, {sdr_dim}-bit SDR, "
          f"{num_active} active, {num_queries} queries")

    # Generate random SDRs
    sdrs = np.zeros((num_nodes, sdr_dim), dtype=np.uint8)
    for i in range(num_nodes):
        bits = rng.choice(sdr_dim, num_active, replace=False)
        sdrs[i, bits] = 1

    queries = np.zeros((num_queries, sdr_dim), dtype=np.uint8)
    for i in range(num_queries):
        bits = rng.choice(sdr_dim, num_active, replace=False)
        queries[i, bits] = 1

    # ── Linear scan ──
    def linear_find_nearest(query, k=10):
        active = np.sum(query)
        scores = []
        for i in range(num_nodes):
            overlap = int(np.sum(query & sdrs[i]))
            if overlap > 0:
                scores.append((i, overlap / active))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    t0 = time.time()
    linear_results = []
    for q in queries:
        linear_results.append(linear_find_nearest(q))
    linear_time = time.time() - t0

    # ── Inverted index ──
    idx = SDRInvertedIndex(sdr_dim)
    t_build = time.time()
    for i in range(num_nodes):
        idx.add(i, sdrs[i])
    build_time = time.time() - t_build

    t0 = time.time()
    index_results = []
    for q in queries:
        index_results.append(idx.query(q, k=10))
    index_time = time.time() - t0

    # ── Verify correctness ──
    mismatches = 0
    for i in range(num_queries):
        linear_top = set(nid for nid, _ in linear_results[i])
        index_top = set(nid for nid, _ in index_results[i])
        if linear_top != index_top:
            mismatches += 1

    speedup = linear_time / index_time if index_time > 0 else float('inf')

    print(f"  Linear scan:    {linear_time:.3f}s ({linear_time/num_queries*1000:.1f}ms/query)")
    print(f"  Inverted index: {index_time:.3f}s ({index_time/num_queries*1000:.1f}ms/query)")
    print(f"  Index build:    {build_time:.3f}s")
    print(f"  Speedup:        {speedup:.1f}x")
    print(f"  Result match:   {num_queries - mismatches}/{num_queries}")
    print(f"  Index stats:    {idx.stats()}")

    return speedup


if __name__ == "__main__":
    print("SDR Inverted Index — Scalability Fix")
    print("=" * 60)

    for n in [1000, 5000, 10000, 50000]:
        benchmark_lookup(num_nodes=n, num_queries=50)
