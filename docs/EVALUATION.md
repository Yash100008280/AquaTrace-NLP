# Evaluation — 14 December 2026

## Dataset and tests
800 chunks (520 PDF, 214 CSV, 66 HTML) from 18 sources; zero exact duplicate chunks. Latest annotation file contains 218 labeled examples, but the earlier classification experiment used 54 training, 15 validation and 11 test examples in its saved split. No final independent test-set score is claimed. Final regression run: 332 passed in 9.57 seconds; see `outputs/evaluation/final_test_results.txt`.

## Classification validation
| Experiment | Accuracy | Macro F1 |
|---|---:|---:|
| E1 TF-IDF Logistic Regression | .4667 | .4278 |
| E2 DistilBERT 3 epochs | .2667 | .0702 |
| E2b DistilBERT 8 epochs | .4000 | .1786 |
| E2c DistilBERT 8 epochs weighted | .4667 | .3687 |

E1 has highest macro F1. E2 to E2b changed both epochs and gradient accumulation; the effects cannot be isolated. Small validation size and class imbalance limit conclusions. See `evaluation/classification/experiment_comparison.csv`.

## Retrieval
All results below use **one annotated query**, not a representative benchmark. F1 by retrieval depth:

| Method | K=5 | K=10 | K=20 |
|---|---:|---:|---:|
| BM25 | .4762 | .7692 | .7222 |
| Semantic | .3810 | .4615 | .3889 |
| Graph | 0 | 0 | 0 |
| Hybrid | .4762 | .7692 | .8333 |
| Adaptive | .4762 | .7692 | .7222 |
| Hybrid rerank | .4762 | .7692 | .8333 |
| Adaptive rerank | .4762 | .7692 | .7222 |

At K=20 hybrid and hybrid rerank retrieved 15 of 16 annotated relevant chunks (precision .75, recall .9375). Reranking increased MAP from .9167 to .9301 and NDCG from .9549 to .9583, with recorded latency increasing from 6.82 to 87.85 ms. This is not a controlled repeated timing study. See `evaluation/retrieval/benchmark_summary_k*.csv`.

## Knowledge graph
1,612 nodes, four edges, 1,604 isolated nodes (99.50%), 1,608 weak components, largest component two nodes. All four edges have recorded provenance; no self-loops. Structural checks do not establish semantic correctness. See `evaluation/knowledge_graph/graph_metrics.json`.

## Verification case study
Four controlled NLI diagnostic pairs passed. On the definition claim, maximum entailment increased from .0580 to .9749 after sentence-focused verification; claim normalization and decomposition subsequently enabled extraction and verification of that definition in the investigation. The numerical compound claim remained ineligible. Scores are model outputs, not calibrated factual probabilities.

Question: What is microcystin?

| Mode | Supported | Unresolved | Citations | Observed latency |
|---|---:|---:|---:|---:|
| Different-source requirement | 0 | 3 | 0 | 7.52 s |
| Original-source reuse allowed | 2 | 1 | 1 | 1.67 s |

This single Streamlit smoke test demonstrates answer generation and abstention. Caching and initialization may confound latency; no general speedup or accuracy claim is made. Original-source reuse is not independent corroboration.
