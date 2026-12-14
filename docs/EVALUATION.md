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

## Expanded Scientific Classification

The expanded experiment includes:

- 76 open-access scientific papers
- 1,251 extracted sections
- 2,557 scientific text chunks
- 600 AI-reviewed passages
- 508 accepted classification candidates
- 355 training samples
- 80 validation samples
- 73 test samples
- Zero document ID and chunk ID leakage

| Model | Validation Accuracy | Validation Macro F1 | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.6000 | 0.4768 | 0.6712 | 0.6706 |
| DistilBERT | 0.6375 | 0.6140 | 0.6849 | 0.6434 |

DistilBERT was selected using validation macro F1.
The best checkpoint was obtained at epoch 3.

Training time:
- TF-IDF: 0.4089 seconds
- DistilBERT: 76.0677 seconds

Test inference time:
- TF-IDF: 0.0192 seconds
- DistilBERT: 0.1576 seconds

Final regression testing: 332 tests passed.

The Streamlit application supports scientific investigation
and scientific passage classification with both models.

### Limitations

The expanded dataset uses AI-assisted weak supervision.
All expanded reference labels are AI-proposed.
Independent human verification was not completed.

Reported metrics measure agreement with AI-proposed
reference labels, not independently established accuracy.

The 50 percent low-confidence warning threshold is
heuristic and has not been calibrated.

DistilBERT may truncate passages beyond 256 tokens.
Timing comparisons are hardware dependent.

Document-level splitting does not guarantee the absence
of semantically similar passages across documents.

### Reproduction

Run from the repository root with the required
datasets and dependencies available:

    python -m scripts.prepare_expanded_dataset
    python -m training.train_expanded_tfidf
    python -m training.train_expanded_distilbert
    python -m scripts.compare_expanded_models

Model checkpoints are generated locally under models/expanded/.

Scientific source attribution is provided in
docs/SCIENTIFIC_SOURCES.md.

## Final experimental evaluation

### Dataset

- Documents: 94
- Indexed chunks: 3355
- Extracted entity mentions: 49191
- Extracted numerical facts: 283
- Knowledge graph nodes: 4613
- Knowledge graph edges: 496

### Classification evaluation

The expanded dataset contains 508 AI-assisted labeled examples.
Document-grouped splitting produced 355 training, 80 validation
and 73 test examples.

| Model | Validation Accuracy | Validation Macro F1 | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 60.00% | 47.68% | 67.12% | 67.06% |
| Fine-tuned DistilBERT | 63.75% | 61.40% | 68.49% | 64.34% |

DistilBERT was selected using validation macro F1.
However, TF-IDF achieved higher test macro F1.

### Held-out retrieval evaluation

The held-out benchmark contains 60 questions across six
categories, with 70 reference evidence associations.

All seven retrieval strategies were evaluated at K=5,
producing 420 retrieval executions.

| Strategy | Known Precision@5 | Known Recall@5 | MRR | Mean Latency (ms) |
|---|---:|---:|---:|---:|
| BM25 | 0.1700 | 0.7667 | 0.6894 | 4.51 |
| Semantic | 0.0800 | 0.3833 | 0.2742 | 8.77 |
| Graph | 0.0000 | 0.0000 | 0.0000 | 0.95 |
| Hybrid | 0.1367 | 0.6500 | 0.4606 | 13.39 |
| Adaptive | 0.1167 | 0.5583 | 0.3733 | 11.16 |
| Hybrid + Reranker | 0.1567 | 0.7167 | 0.5411 | 69.65 |
| Adaptive + Reranker | 0.1367 | 0.6250 | 0.4942 | 55.64 |

BM25 achieved the highest held-out known evidence recall.
The reference evidence is non-exhaustive, so these metrics
measure retrieval of known evidence rather than all relevant
documents.

### Ablation analysis

- Hybrid retrieval reduced recall by 11.67 percentage
  points compared with BM25.
- Hybrid reranking improved recall by 6.67 percentage
  points compared with hybrid retrieval without reranking.
- Adaptive routing reduced recall by 9.17 percentage
  points compared with static hybrid retrieval.
- Hybrid reranking was approximately 15.43 times slower
  than BM25.

Additional architectural complexity did not consistently
improve held-out retrieval performance.

### Graph retrieval failure analysis

Of the 60 held-out queries:

- 33 had no linked query entities.
- 6 linked entities but returned no results.
- 21 returned five results.
- No known reference evidence was retrieved.

All 496 graph edges contained valid chunk references.
However, 480 edges represented structural measurement
relationships and only 16 represented semantic relationships.

Entity-linking limitations and sparse semantic connectivity
contributed to poor graph retrieval coverage.
The ranking failure among nonempty results remains unresolved.

### End-to-end answer evaluation

| Metric | Result |
|---|---:|
| Queries evaluated | 60 |
| Execution errors | 0 |
| Retrieved evidence fallback | 47 |
| Structured measurement responses | 10 |
| Verified finding responses | 3 |
| Answerable-query abstention rate | 78.33% |
| Mean known citation recall | 56.67% |
| Mean latency | 1098.85 ms |
| P95 latency | 1921.49 ms |
| Maximum observed process RAM | 1784.33 MB |
| Peak allocated GPU memory | 557.00 MB |

Preliminary AI-assisted direct answer assessment:

- Fully correct: 0/60
- Partially correct: 10/60
- Not directly correct: 50/60

Numerical responses returned broader measurement collections
instead of selecting the exact requested dates and activities.

NLI verification does not guarantee direct answer correctness.
Independent faithfulness and citation accuracy grading
remain incomplete.

### Abstention evaluation

Twenty proposed unanswerable questions were evaluated.

| Category | Abstained |
|---|---:|
| Missing data | 5/5 |
| Future information | 5/5 |
| False premise | 4/5 |
| Out of scope | 5/5 |
| Total | 19/20 |

The observed abstention rate was 95%.
However, the system also abstained on 78.33% of answerable
questions, demonstrating excessive conservatism.

The negative questions have not received independent corpus
review. Non-abstention is not automatically hallucination,
particularly when correcting a false premise.

### Software validation

- Regression tests: 335 passed.
- Dependency compatibility: PASS.
- Frozen evaluation snapshot validation: PASS.

### Evaluation artifacts

Detailed results are available under:

- evaluation/heldout/
- evaluation/retrieval_v2/
- outputs/evaluation/expanded/
- outputs/evaluation/final_regression_results.txt

### Evaluation limitations

Reference questions, evidence judgments and preliminary
answer assessments were AI-assisted.

Independent human verification remains incomplete.
Consequently, the evaluation does not yet satisfy the
independently verified benchmark requirement.

The frozen results are retained without post-test tuning.
