"""
Continual Learning Metrics
===========================
Standard metrics from the CL literature for evaluating
catastrophic forgetting and forward/backward transfer.

References:
  - Lopez-Paz & Ranzato, "Gradient Episodic Memory" (2017)
  - Chaudhry et al., "Riemannian Walk for Incremental Learning" (2018)
"""

import numpy as np
from typing import Optional


def compute_metrics(accuracy_matrix: np.ndarray) -> dict:
    """
    Compute standard continual learning metrics from an accuracy matrix.

    Args:
        accuracy_matrix: shape (T, T) where entry [i, j] is the accuracy
            on task j's test set after training on tasks 0..i.
            Only entries where j <= i are valid (can't test on unseen tasks).

    Returns:
        dict with:
          - average_accuracy (AA): mean accuracy after final task
          - backward_transfer (BWT): how much old tasks degrade
          - forward_transfer (FWT): how well new tasks start
          - forgetting: max per-task accuracy minus final accuracy
          - per_task_final: final accuracy on each task
    """
    T = accuracy_matrix.shape[0]

    # Average Accuracy: mean of diagonal after last task
    # (i.e., accuracy on each task right after learning it)
    # Actually, standard AA = mean of final row
    final_row = accuracy_matrix[-1, :]
    aa = np.mean(final_row)

    # Backward Transfer: how much previously learned tasks changed
    # BWT = (1/(T-1)) * sum_{j=0}^{T-2} (a[T-1,j] - a[j,j])
    bwt = 0.0
    if T > 1:
        for j in range(T - 1):
            bwt += accuracy_matrix[-1, j] - accuracy_matrix[j, j]
        bwt /= (T - 1)

    # Forward Transfer: how well the model does on new tasks before
    # training (compared to random). Requires a[i-1, i] to be measured.
    # FWT = (1/(T-1)) * sum_{i=1}^{T-1} (a[i-1, i] - random_baseline)
    # For 5-class tasks on CIFAR-100, random = 0.20
    # We skip this if not measured (zeros in upper triangle)
    fwt = None  # Computed separately if pre-task accuracy is measured

    # Forgetting: per-task max accuracy minus final accuracy
    forgetting_per_task = []
    for j in range(T):
        max_acc = max(accuracy_matrix[i, j] for i in range(j, T))
        forgetting_per_task.append(max_acc - accuracy_matrix[-1, j])
    avg_forgetting = np.mean(forgetting_per_task)

    return {
        "average_accuracy": float(aa),
        "backward_transfer": float(bwt),
        "average_forgetting": float(avg_forgetting),
        "per_task_forgetting": [float(f) for f in forgetting_per_task],
        "per_task_final": [float(a) for a in final_row],
    }


def print_metrics(metrics: dict, name: str = "System"):
    """Pretty-print metrics."""
    print(f"\n  {name}:")
    print(f"    Average Accuracy (AA):    {metrics['average_accuracy']:.1%}")
    print(f"    Backward Transfer (BWT):  {metrics['backward_transfer']:+.1%}")
    print(f"    Average Forgetting:       {metrics['average_forgetting']:.1%}")
    worst_task = np.argmax(metrics['per_task_forgetting'])
    print(f"    Worst forgetting: task {worst_task} "
          f"({metrics['per_task_forgetting'][worst_task]:.1%})")


def build_accuracy_matrix(results_by_phase: list[dict], num_tasks: int) -> np.ndarray:
    """
    Build the T×T accuracy matrix from per-phase result dicts.

    Each result dict should have:
      - "task_accuracies": dict mapping task_id → accuracy
    """
    mat = np.zeros((num_tasks, num_tasks))
    for phase_idx, result in enumerate(results_by_phase):
        for task_id, acc in result["task_accuracies"].items():
            if task_id < num_tasks:
                mat[phase_idx, task_id] = acc
    return mat
