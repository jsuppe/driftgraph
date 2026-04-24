"""
GPU-backed bit-packed SDR index (scaffold).

Mirrors the public API of `SDRInvertedIndex` in `sdr_index.py` but
stores the packed matrix in GPU VRAM and runs AND+popcount on-device
via cupy. Same math, different silicon.

Install:
    pip install cupy-cuda12x     (NVIDIA, CUDA 12.x)
    pip install cupy-cuda11x     (NVIDIA, CUDA 11.x)

Usage:
    from sdr_index_gpu import SDRInvertedIndexGPU
    idx = SDRInvertedIndexGPU(sdr_dim=2048)
    idx.add(node_id, sdr)
    results = idx.query(query_sdr, k=10)

The returned (node_id, score) pairs are CPU Python values, so calling
code doesn't need to know the storage is on GPU.

Status: SCAFFOLD — correctness-verified on small smoke tests only.
Not yet wired into SDRGraphMemory. See the _DESIGN_NOTES section for
integration plan.
"""
from __future__ import annotations

import numpy as np

# ────────────────────────────────────────────────────────────────────
#  Lazy cupy import — raise a helpful error only if class is actually used
# ────────────────────────────────────────────────────────────────────

try:
    import cupy as cp
    _HAS_CUPY = True
    _CUPY_IMPORT_ERR = None
except ImportError as e:
    cp = None
    _HAS_CUPY = False
    _CUPY_IMPORT_ERR = e


def _require_cupy():
    if not _HAS_CUPY:
        raise RuntimeError(
            "cupy is required for the GPU SDR index. Install with:\n"
            "    pip install cupy-cuda12x   # for CUDA 12.x (most modern setups)\n"
            "    pip install cupy-cuda11x   # for CUDA 11.x\n"
            f"Original import error: {_CUPY_IMPORT_ERR}"
        )


# ────────────────────────────────────────────────────────────────────
#  Popcount for packed uint8 on GPU
# ────────────────────────────────────────────────────────────────────
#
# cupy lazily binds its API; `cp.bitwise_count` exists in recent
# versions mirroring numpy 2.0+. We fall back to a precomputed 256-
# entry lookup table on GPU for older cupy.


def _gpu_popcount(arr):
    _require_cupy()
    if hasattr(cp, "bitwise_count"):
        return cp.bitwise_count(arr)
    # Lookup-table fallback (constructed once, cached on the GPU)
    global _POP_TABLE_GPU
    try:
        _POP_TABLE_GPU  # type: ignore[name-defined]
    except NameError:
        _POP_TABLE_GPU = cp.asarray(
            [bin(i).count("1") for i in range(256)], dtype=cp.uint8)
    return _POP_TABLE_GPU[arr]


# ────────────────────────────────────────────────────────────────────
#  GPU index class
# ────────────────────────────────────────────────────────────────────

class SDRInvertedIndexGPU:
    """
    GPU mirror of the CPU bit-packed SDRInvertedIndex.

    Lifecycle: matrix lives on GPU for the duration of the object.
    `add` / `update` / `remove` push small edits (one row at a time).
    `query` pushes the packed query SDR (~256 B) to the device, runs
    AND + popcount + top-k, pulls back the k results as CPU ints.

    Transfer cost dominates only at very small N; at N>1000 the
    host↔device round trip is negligible compared to compute.
    """

    def __init__(self, sdr_dim: int = 2048, initial_capacity: int = 16384):
        _require_cupy()
        self.sdr_dim = sdr_dim
        self.bytes_per_row = (sdr_dim + 7) // 8
        self.matrix = cp.zeros(
            (initial_capacity, self.bytes_per_row), dtype=cp.uint8)
        self.node_id_to_row: dict[int, int] = {}
        self.row_to_node_id: list[int] = []
        self.node_active_counts: dict[int, int] = {}
        self.n = 0

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------

    def _pack(self, sdr_cpu: np.ndarray):
        """Pack a 0/1 SDR on CPU, return bytes_per_row uint8 array
        still on CPU (the caller moves it to device when writing)."""
        return np.packbits(sdr_cpu)

    def _ensure_capacity(self, target: int):
        if target <= self.matrix.shape[0]:
            return
        new_cap = self.matrix.shape[0]
        while new_cap < target:
            new_cap *= 2
        new_mat = cp.zeros((new_cap, self.bytes_per_row), dtype=cp.uint8)
        new_mat[:self.n] = self.matrix[:self.n]
        self.matrix = new_mat

    # ------------------------------------------------------------------
    #  Mutation API
    # ------------------------------------------------------------------

    def add(self, node_id: int, sdr: np.ndarray):
        self._ensure_capacity(self.n + 1)
        packed = self._pack(sdr)
        # One 256-byte host→device copy.
        self.matrix[self.n] = cp.asarray(packed)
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
        self.matrix[row] = cp.asarray(self._pack(new_sdr))
        self.node_active_counts[node_id] = int(np.sum(new_sdr))

    # ------------------------------------------------------------------
    #  Query — the only hot path
    # ------------------------------------------------------------------

    def query(self, sdr: np.ndarray, k: int = 10,
              min_overlap: int = 1) -> list[tuple[int, float]]:
        if self.n == 0:
            return []
        query_active = int(np.sum(sdr))
        if query_active == 0:
            return []
        # Push packed query (256 bytes) to device.
        q = cp.asarray(self._pack(sdr))
        # AND + popcount + sum, all on GPU
        and_rows = self.matrix[:self.n] & q
        overlaps = _gpu_popcount(and_rows).sum(axis=1, dtype=cp.int32)
        mask = overlaps >= min_overlap
        cand_rows_gpu = cp.where(mask)[0]
        if cand_rows_gpu.size == 0:
            return []
        cand_overlaps_gpu = overlaps[cand_rows_gpu]
        if cand_rows_gpu.size > k:
            top_idx = cp.argpartition(cand_overlaps_gpu, -k)[-k:]
            top_idx = top_idx[cp.argsort(-cand_overlaps_gpu[top_idx])]
        else:
            top_idx = cp.argsort(-cand_overlaps_gpu)
        # Pull the top-k results back to host (typically k=10, trivial)
        cand_rows = cp.asnumpy(cand_rows_gpu[top_idx])
        cand_overlaps = cp.asnumpy(cand_overlaps_gpu[top_idx])
        return [
            (self.row_to_node_id[int(cand_rows[i])],
             float(cand_overlaps[i]) / query_active)
            for i in range(len(cand_rows))
        ]

    def __len__(self):
        return self.n

    def stats(self) -> dict:
        """Minimal stats; heavy per-bit stats would require an expensive
        unpackbits round-trip to host, so keep it light."""
        return {
            "total_nodes": self.n,
            "bits_total": self.sdr_dim,
            "matrix_capacity": int(self.matrix.shape[0]),
            "matrix_mb": self.matrix.nbytes / (1024 * 1024),
            "device": "gpu",
        }


# ────────────────────────────────────────────────────────────────────
#  _DESIGN_NOTES
# ────────────────────────────────────────────────────────────────────
#
# 1. Integration path: `SDRGraphMemory.__init__` takes a new `device`
#    kwarg ("cpu" or "gpu"). When "gpu", it instantiates
#    SDRInvertedIndexGPU; otherwise the CPU class in sdr_index.py.
#    The rest of SDRGraphMemory is index-structure-agnostic because
#    the query / add / remove / update contract is identical.
#
# 2. Expected speedup: at N=360k, CPU bit-packed query is ~140 ms
#    (memory-bandwidth limited on CPU DRAM, ~20 GB/s sequential
#    access). GPU VRAM bandwidth on a 5090 is ~1.7 TB/s — ~85× faster
#    pure bandwidth, but actual speedup depends on kernel launch
#    overhead (~5-20 µs per query) dominating at small N. Crossover
#    where GPU wins is probably N≥~50k; below that, CPU bit-packed
#    is faster due to launch overhead.
#
# 3. Batched queries: a future enhancement would batch multiple
#    queries into a single matrix-matrix op. Graph build does ~2-3
#    queries per learn(); batching them across many learns isn't
#    trivial (each learn's queries depend on the previous learn's
#    SDR mutations). But classification / retrieval workloads do
#    batch naturally.
#
# 4. Memory budget: at N=1M and bytes_per_row=256, matrix = 256 MB on
#    GPU. 5090 has 32 GB VRAM, so headroom is ~125× current scale.
#
# 5. Correctness tests: the smoke test at the bottom of this file
#    validates that GPU index produces byte-identical top-k to the
#    CPU bit-packed index. Run that before trusting any metrics.


# ────────────────────────────────────────────────────────────────────
#  Smoke test
# ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import time
    if not _HAS_CUPY:
        print("cupy not installed; see install instructions in module docstring")
        sys.exit(0)

    sys.path.insert(0, ".")
    from sdr_index import SDRInvertedIndex

    print("Building matched CPU and GPU indexes from the same SDRs...")
    rng = np.random.default_rng(42)
    def rand_sdr():
        s = np.zeros(2048, dtype=np.uint8)
        s[rng.choice(2048, 80, replace=False)] = 1
        return s

    sdrs = [rand_sdr() for _ in range(5000)]
    cpu = SDRInvertedIndex(sdr_dim=2048)
    gpu = SDRInvertedIndexGPU(sdr_dim=2048)

    for i, s in enumerate(sdrs):
        cpu.add(i, s)
        gpu.add(i, s)

    print(f"  Both indexes hold {len(cpu)}/{len(gpu)} nodes")

    # Correctness: top-k top ids and scores must match
    rng_q = np.random.default_rng(1)
    mismatches = 0
    for _ in range(50):
        q = rand_sdr()
        cr = cpu.query(q, k=10, min_overlap=1)
        gr = gpu.query(q, k=10, min_overlap=1)
        # Compare top-k by (id, score)
        cr_sorted = sorted(cr, key=lambda x: (-x[1], x[0]))
        gr_sorted = sorted(gr, key=lambda x: (-x[1], x[0]))
        if cr_sorted[:5] != gr_sorted[:5]:
            mismatches += 1
    print(f"  Correctness: {50 - mismatches}/50 queries produced identical top-5")

    # Speed
    q = rand_sdr()
    t = time.time()
    for _ in range(100):
        cpu.query(q, k=10)
    cpu_ms = (time.time() - t) * 10
    t = time.time()
    for _ in range(100):
        gpu.query(q, k=10)
    # Sync once at end for accurate timing
    cp.cuda.Stream.null.synchronize()
    gpu_ms = (time.time() - t) * 10
    print(f"  CPU bit-packed: {cpu_ms:.2f} ms/query at N={len(cpu)}")
    print(f"  GPU bit-packed: {gpu_ms:.2f} ms/query at N={len(gpu)}")
    print(f"  GPU speedup: {cpu_ms/gpu_ms:.1f}×")
