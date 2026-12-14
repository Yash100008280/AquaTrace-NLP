# Limitations and future work

- Retrieval evaluation covers only one annotated query; expand judgments and use held-out queries.
- Classification validation is small and imbalanced; improve source diversity, labeling and held-out testing.
- Graph connectivity is extremely sparse; validate relationship precision and improve coverage before relying on multi-hop graph reasoning.
- Numerical claims are conservatively deferred, not verified by a complete numerical reasoning engine.
- Claim decomposition, plural normalization and sentence selection are narrow heuristics; they may omit qualifications or select misleading passages.
- NLI scores are not scientific proof; false entailment, domain shift and truncation remain risks. Human evidence review is necessary.
- Different-file verification may abstain and does not guarantee independent scientific sources.
- Full fresh-clone reproducibility, source rights review, exact CSV export metadata and model revision pinning remain to be confirmed.
- The 332 passing tests establish regression-suite success, not comprehensive correctness or safety.

## Final system limitations

### 1. Dataset and annotation

- The corpus contains 94 sources and 3355 chunks.
- Scientific sources dominate the corpus.
- Classification annotations are AI-assisted.
- Independent annotation verification remains incomplete.
- Exact duplicate removal does not guarantee removal of
  semantic or near-duplicate content.

### 2. Classification

- DistilBERT achieved 68.49% test accuracy.
- Its test macro F1 was 64.34%, compared with 67.06%
  for TF-IDF and Logistic Regression.
- Classification confidence is not calibrated.
- Minority classes remain challenging.

### 3. Retrieval

- BM25 achieved the highest held-out known evidence recall
  at 76.67%.
- Hybrid reranking achieved 71.67%.
- Adaptive routing did not outperform static retrieval.
- Graph retrieval achieved zero known evidence recall.
- Reference evidence judgments are non-exhaustive.

### 4. Knowledge graph

- Only 16 of 496 edges represent semantic relationships.
- The remaining 480 edges represent structural measurements.
- 33 of 60 queries failed to link any graph entities.
- Six additional queries linked entities but returned no results.
- Relationship extraction does not establish scientific truth.

### 5. Numerical reasoning

- Exact sampling dates and activity identifiers are not
  fully enforced during structured retrieval.
- Measurement comparisons require compatible units,
  chemical basis, sample fractions and sampling context.
- Missing metadata limits reliable comparisons.
- Dataset-reported measurements are not independently
  corroborated scientific findings.

### 6. Claim verification

- NLI models can incorrectly infer entailment or contradiction.
- Conservative explicit-negation filtering can miss implicit
  or paraphrased contradictions.
- Independent-source retrieval does not guarantee that
  sources are scientifically independent.
- Claim extraction can produce incomplete statements.

### 7. Answer generation

- Preliminary assessment found zero fully correct direct
  answers, ten partially correct and fifty incorrect.
- Answerable-query abstention was 78.33%.
- Abstention on proposed unanswerable queries was 95%.
- Retrieved evidence and citations do not guarantee
  answer correctness or faithfulness.

### 8. Evaluation validity

- Held-out questions and reference evidence were AI-assisted.
- Independent human verification remains outstanding.
- The independently verified benchmark requirement
  has therefore not yet been satisfied.
- Negative-query answerability requires corpus review.
- Faithfulness and citation accuracy require further grading.
- Results are specific to the evaluated corpus and hardware.

### 9. Reproducibility

- Local dependency validation passed.
- All 335 regression tests passed.
- Frozen snapshot validation passed.
- Fresh-clone installation remains untested.
- Exact automated corpus reconstruction remains incomplete.
- The snapshot does not fingerprint every model and index.
- Source redistribution permissions require review.

### 10. Responsible use

AquaTrace NLP is an experimental academic research prototype.
It is not a validated environmental forecasting, regulatory,
medical or public-health decision-making system.

Scientific findings and measurement interpretations require
qualified human review.

### Future work

- Improve domain-specific entity linking.
- Expand semantic graph connectivity.
- Enforce exact sampling-date and activity constraints.
- Improve claim extraction and verification.
- Calibrate classification confidence.
- Obtain independent human evaluation.
- Automate and verify complete corpus reconstruction.

These improvements are proposed future work and were not
applied to the frozen held-out evaluation system.
