# Neurogenetic Sparse Graph Memory

## Project documentation

This documentation captures the complete research and development of a biologically-inspired continual learning architecture. The project spans from initial concept exploration through literature review, four phases of prototype development, a full CIFAR-100 benchmark suite, a workshop paper draft, and forward-looking design work on biological encoders and brain-inspired distributed architectures.

### Documents

| File | Contents |
|---|---|
| `01-CONCEPT-AND-MOTIVATION.md` | The original idea, how it was refined, and why it matters |
| `02-LITERATURE-REVIEW.md` | Prior work surveyed, what exists, what's novel in our approach |
| `03-PROTOTYPE-PHASES.md` | Phases 1-4 on sklearn digits: what was built, what worked, what didn't |
| `04-ARCHITECTURE-DEEP-DIVE.md` | Every component of the system explained in detail |
| `05-CIFAR100-BENCHMARK-SUITE.md` | The benchmark codebase: every file, what it does, how to run it |
| `06-BENCHMARK-RESULTS.md` | Final 20-task results, analysis, and interpretation |
| `07-BUGS-AND-FIXES.md` | Critical bugs discovered and how they were resolved |
| `08-HYPERPARAMETERS.md` | All 12 parameters: what they control, sensitivity, interactions |
| `09-WEAKNESSES-AND-MITIGATIONS.md` | 9 identified weaknesses, what was done about each |
| `10-THEORETICAL-ANALYSIS.md` | Capacity bounds, forgetting bounds, ripple convergence |
| `11-PAPER-DRAFT.md` | Paper status, verified references, submission strategy |
| `12-BIOLOGICAL-ENCODERS.md` | Vision and audio encoder designs modeled on brain pathways |
| `13-FUTURE-APPLICATIONS.md` | Log analysis, development agents, OLMo integration, audio-native LLM |
| `14-BRAIN-ARCHITECTURE-VISION.md` | The long-term vision: distributed SDR graphs modeling brain regions |
| `15-OPEN-QUESTIONS-AND-NEXT-STEPS.md` | What remains unresolved and what to do next |
| `16-ROADMAP.md` | Living progress tracker — completed phases, in-flight work, decision log |

### Key results

| System | Avg Accuracy | BWT | Forgetting | Storage |
|---|---|---|---|---|
| **SDR Graph Memory** | **31.7%** | -24.7% | 23.6% | 13,485 nodes |
| KNN (store-all) | 36.0% | -12.4% | 11.8% | 50,000 samples |
| EWC prototypes | 18.1% | -10.8% | 10.2% | 2,000 protos |
| Naive (no protection) | 18.0% | -10.8% | 10.2% | 2,000 protos |

### Code artifacts

| File/Directory | Description |
|---|---|
| `sdr_graph_memory.py` | Phase 1 prototype (sklearn digits) |
| `sdr_graph_memory_v2.py` | Phase 2: refinement spawning, importance, KNN baseline |
| `sdr_graph_memory_v3.py` | Phase 3: whitened encoder, confusion detection, graph-walk classification |
| `sdr_graph_memory_v4.py` | Phase 4: contrastive encoder (online Hebbian adaptation) |
| `sdr-benchmark/` | Full CIFAR-100 benchmark suite (packaged as tar.gz) |
| `paper_final.md` | Workshop paper draft with final results |

### Session timeline

This work was conducted in a single extended session beginning April 17, 2026. The progression was: concept exploration → literature review → Phase 1-4 prototypes (all on digits) → CIFAR-100 benchmark suite → user ran benchmark on Windows (GPU for features, CPU for graph) → bugs found and fixed (contrastive drift, aggressive pruning) → re-run with frozen encoder → 20-task run completed → weakness analysis (9 weaknesses identified and addressed) → paper drafted → citations audited and fabrications removed → final paper with results → future vision discussions (biological encoders, continuous awareness, brain architecture, audio-native LLM, log analysis agents) → sensitivity analysis on both digits and CIFAR-100 → theory.py fixed (scipy removed, capacity confirmed at 3.3 trillion) → memory analysis run (graph larger at small scale, genuine savings at CIFAR-100+) → ablation study run and fixed (wrong parameters initially) → critical finding: importance weighting is provably negligible; the system's anti-forgetting mechanism is structural (spawn + confusion detection), not weight protection.

### Key insight from combined theory + ablation

The theoretical analysis proves that per-bit importance weighting at our settings (decay=0.9995, lr=0.005) provides effectively zero long-term protection — P(bit survives 5-task gap) ≈ 0.0001. The ablation study confirms this: removing importance weighting changes accuracy by 0.0%. The system prevents forgetting through structural mechanisms (growing new nodes, blocking cross-class contamination) rather than weight protection. This parallels biological pattern separation in the hippocampus.
