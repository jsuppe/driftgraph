"""
analyze_5seed.py
================
Dig past the headline averages in results/cifar100_5seed/. What does the
per-task data say?
"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

OUT = Path(__file__).parent / "results" / "cifar100_5seed"
SEEDS = [42, 43, 44, 45, 46]
SYSTEMS = {
    "Graph": "SDR_Graph_Memory",
    "KNN":   "KNN_store-all",
    "EWC":   "EWC_prototypes",
    "Naive": "Naive_no_protect",
}

# mats[system][seed] = (20,20) acc matrix; mats[s][i,j] = acc on task j after training task i
mats: dict[str, dict[int, np.ndarray]] = {s: {} for s in SYSTEMS}
for nice, safe in SYSTEMS.items():
    for seed in SEEDS:
        mats[nice][seed] = np.load(OUT / f"acc_matrix_{safe}_seed{seed}.npy")

NTASK = 20

def report_overall():
    print("=== Average accuracy after all 20 tasks (final row average) ===")
    for nice in SYSTEMS:
        aa = np.array([np.mean(mats[nice][s][-1, :]) for s in SEEDS])
        print(f"  {nice:>6}: {aa.mean()*100:5.2f}% ± {aa.std(ddof=1)*100:.2f}  (range {aa.min()*100:5.2f}-{aa.max()*100:5.2f})")

def report_pairwise_gap():
    print("\n=== Graph - X gap per seed (negative = Graph loses) ===")
    print(f"  {'seed':>6} {'Graph':>7} {'vs KNN':>9} {'vs EWC':>9} {'vs Naive':>10}")
    for seed in SEEDS:
        g = np.mean(mats["Graph"][seed][-1, :]) * 100
        k = np.mean(mats["KNN"][seed][-1, :]) * 100
        e = np.mean(mats["EWC"][seed][-1, :]) * 100
        n = np.mean(mats["Naive"][seed][-1, :]) * 100
        print(f"  {seed:>6} {g:>6.2f}% {g-k:>+8.2f}  {g-e:>+8.2f}  {g-n:>+9.2f}")

def report_per_task_difficulty():
    print("\n=== Per-task final accuracy (mean across 5 seeds, 100 numbers averaged per cell) ===")
    print(f"  {'task':>5}  {'Graph':>7}  {'KNN':>7}  {'EWC':>7}  {'Naive':>7}  {'Graph-KNN':>10}")
    for t in range(NTASK):
        g = np.mean([mats["Graph"][s][-1, t] for s in SEEDS]) * 100
        k = np.mean([mats["KNN"][s][-1, t] for s in SEEDS]) * 100
        e = np.mean([mats["EWC"][s][-1, t] for s in SEEDS]) * 100
        n = np.mean([mats["Naive"][s][-1, t] for s in SEEDS]) * 100
        print(f"  T{t:<4} {g:>6.1f}%  {k:>6.1f}%  {e:>6.1f}%  {n:>6.1f}%  {g-k:>+9.1f}")

def report_when_graph_wins():
    print("\n=== Where does Graph beat KNN at task end? (per seed, count of tasks won) ===")
    for seed in SEEDS:
        g = mats["Graph"][seed][-1, :]
        k = mats["KNN"][seed][-1, :]
        wins = int(np.sum(g > k))
        ties = int(np.sum(np.abs(g - k) < 0.001))
        diffs = g - k
        biggest_win = float(np.max(diffs)) * 100
        biggest_loss = float(np.min(diffs)) * 100
        print(f"  seed {seed}: Graph beats KNN on {wins}/20 tasks (ties {ties}), "
              f"biggest win +{biggest_win:.1f}pp, biggest loss {biggest_loss:.1f}pp")

def report_first_vs_last_task():
    print("\n=== Task 0 (first learned) retention across all 5 seeds ===")
    for nice in SYSTEMS:
        # peak = accuracy on task 0 right after learning it (mats[s][0, 0])
        # final = accuracy on task 0 after 19 more tasks (mats[s][-1, 0])
        peaks = [mats[nice][s][0, 0] for s in SEEDS]
        finals = [mats[nice][s][-1, 0] for s in SEEDS]
        forgot = [p - f for p, f in zip(peaks, finals)]
        print(f"  {nice:>6}: peak {np.mean(peaks)*100:5.1f}±{np.std(peaks, ddof=1)*100:.1f}%  "
              f"→ final {np.mean(finals)*100:5.1f}±{np.std(finals, ddof=1)*100:.1f}%  "
              f"(forgot {np.mean(forgot)*100:5.1f}±{np.std(forgot, ddof=1)*100:.1f}pp)")

def report_forgetting_curve():
    print("\n=== Average accuracy after training task k (k=1..20), 5-seed mean ===")
    print(f"  {'k tasks learned':>16}  {'Graph':>7}  {'KNN':>7}  {'EWC':>7}  {'Naive':>7}")
    for k in range(NTASK):
        row = {}
        for nice in SYSTEMS:
            # accuracy across the k+1 already-learned tasks at training step k
            vals = [np.mean(mats[nice][s][k, :k+1]) for s in SEEDS]
            row[nice] = np.mean(vals) * 100
        print(f"  {k+1:>16}  {row['Graph']:>6.1f}%  {row['KNN']:>6.1f}%  "
              f"{row['EWC']:>6.1f}%  {row['Naive']:>6.1f}%")

def report_seed_signature():
    print("\n=== Per-seed full-final-row signatures (correlation of difficulty across systems) ===")
    print("If easy tasks are easy for everyone, Graph and KNN should be correlated within-seed.")
    for seed in SEEDS:
        g = mats["Graph"][seed][-1, :]
        k = mats["KNN"][seed][-1, :]
        e = mats["EWC"][seed][-1, :]
        r_gk = float(np.corrcoef(g, k)[0, 1])
        r_ge = float(np.corrcoef(g, e)[0, 1])
        r_ke = float(np.corrcoef(k, e)[0, 1])
        print(f"  seed {seed}: r(Graph,KNN)={r_gk:+.3f}  r(Graph,EWC)={r_ge:+.3f}  r(KNN,EWC)={r_ke:+.3f}")

if __name__ == "__main__":
    report_overall()
    report_pairwise_gap()
    report_per_task_difficulty()
    report_when_graph_wins()
    report_first_vs_last_task()
    report_forgetting_curve()
    report_seed_signature()
