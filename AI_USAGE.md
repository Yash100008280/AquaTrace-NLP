# AI Usage Declaration

## Project

AquaTrace NLP — NLP Examination WS2026

## AI Tool

ChatGPT

## Purpose

Generative AI is used as a learning assistant and development support tool for understanding NLP concepts, planning system architecture, drafting code, debugging and preparing documentation.

## Interaction 001 — Project Planning

**Prompt:**

"Please help me develop an individual NLP examination project that satisfies the mandatory requirements and is distinct from generic AI-generated projects."

**AI contribution:**

- Proposed the AquaTrace NLP project concept.
- Suggested the sustainability application domain.
- Proposed adaptive retrieval, context-aware contradiction detection and evidence verification.
- Suggested an experimental evaluation methodology.

**Student decisions:**

- Selected AquaTrace NLP as the examination project.
- Further architecture and implementation decisions will be documented during development.

## Interaction 002 — Project Foundation

**Prompt:**

"Let's finalize AquaTrace NLP. Start Phase 1 from scratch, including project setup, GitHub repository structure, environment setup and detailed explanations. Teach me as we build."

**AI contribution:**

- Proposed the initial repository structure.
- Generated starter Streamlit application code.
- Suggested Python dependencies.
- Generated initial YAML configuration.
- Generated environment tests.
- Drafted README and AI usage documentation.

**Verification activities:**

Pending local execution, code review and testing by the student.

**Corrections and modifications:**

To be recorded after implementation and testing.

## Responsibility

The student is responsible for understanding, verifying, modifying and evaluating all submitted components. AI-generated code and suggested references will not be treated as automatically correct. Experimental results will be obtained through actual execution.

## Interaction 004 — Traditional NLP and Lexical Retrieval

**Prompt:** "phase 3"

**AI contribution:**

- Explained text normalization, tokenization, stemming and lemmatization.
- Proposed scientific terminology-preserving preprocessing.
- Generated initial document chunking implementation.
- Assisted with custom TF-IDF and cosine similarity implementations.
- Assisted with near-duplicate candidate detection.
- Generated a custom BM25 retrieval engine using an inverted index.
- Proposed automated tests and preprocessing experiments.

**Engineering rationale:**

The initial implementation preserves scientific terminology, numerical measurements, dates and negation. Near-duplicate candidates are flagged rather than automatically removed to avoid losing conflicting evidence.

**Student verification:**

Pending actual execution, mathematical verification, code review and testing.

**Limitations:**

Lexical retrieval cannot reliably recognize synonyms or contextual meaning. Incremental retrieval indexing, semantic document classification, transformer-based language understanding and contradiction detection remain under development.

**Corrections and experimental results:**

To be completed using actual implementation findings.

## Interaction 005 — Semantic Retrieval and Vector Embeddings

**Prompt:** Start Phase 4 of AquaTrace NLP: Semantic Retrieval and Vector Embeddings. Teach me the concepts, mathematics, GPU setup, Sentence Transformers and FAISS from scratch as we build.

**AI contribution:**

- Explained static and contextual embeddings, Word2Vec, sentence embeddings, mean pooling and vector normalization.
- Proposed GPU-accelerated embedding generation using PyTorch and Sentence Transformers.
- Assisted with MiniLM embedding integration.
- Assisted with exact and approximate FAISS indexing.
- Proposed tokenizer-aware semantic chunking to reduce input truncation.
- Assisted with index persistence, evidence metadata mapping and automated tests.
- Explained retrieval evaluation metrics.

**Engineering decisions:**

The original custom TF-IDF, cosine similarity, BM25 and near-duplicate detection implementations are retained. MiniLM is selected as an initial lightweight embedding model. GPU-based encoding and CPU-based FAISS indexing are used to balance hardware requirements.

**Student verification:**

Pending local GPU verification, dependency installation, execution, code review and retrieval experiments.

**Limitations:**

Semantic similarity does not establish factual correctness. The current model may struggle with numerical measurements, negation, scientific terminology and temporal constraints. Index updates currently require rebuilding. Model revision pinning, embedding caching and full end-to-end tests remain pending.

**Experimental results:**

To be completed using measured results.

## Interaction 007 — Named Entity Recognition and Hybrid Scientific Entity Extraction

### AI assistance

ChatGPT assisted with understanding BIO tagging, BERT token classification, subword label alignment, character offsets, entity normalization and strict entity-level evaluation.

AI-generated implementation suggestions included:

- Pretrained BERT-based named entity recognition.
- Scientific dictionary-based entity extraction.
- Hybrid entity extraction and overlap resolution.
- Canonical entity normalization.
- Entity mention identifiers and source provenance.
- Dataset-wide entity extraction.
- Deterministic unit tests.

### Engineering decisions

A hybrid approach was selected because general-purpose NER models do not directly support all environmental and scientific entity categories required by AquaTrace NLP.

Scientific parameter distinctions are preserved during normalization to avoid incorrectly merging related but non-equivalent measurements.

### Student verification

Pending execution of the NER demonstration, hybrid extraction demonstration, unit tests and dataset extraction pipeline.

### Limitations

The initial scientific dictionary is manually defined and incomplete. The pretrained model may produce domain-specific recognition errors. Overlap resolution is heuristic, and normalized identifiers do not constitute verified entity linking.

Independent entity-level evaluation and ablation experiments are planned for the evaluation phase.

## Interaction 008 — Scientific Measurement and Context Extraction

### AI assistance

ChatGPT assisted with understanding scientific numerical representations, regular expressions, measurement qualifiers, unit normalization, temporal precision and contextual fact association.

AI-generated implementation suggestions included unit conversion, date extraction, scientific measurement extraction, contextual measurement candidates, source provenance and dataset-wide processing.

### Engineering decisions

- Concentration values are normalized to mg/L.
- Temperature values are normalized to degrees Celsius.
- Original numerical values and units are preserved.
- Measurement ranges and inequality operators are retained.
- Temporal precision is preserved.
- Missing or ambiguous context is explicitly represented.
- Extracted measurements remain unverified candidates.

### Student verification

Pending execution of demonstration scripts, unit tests, dataset processing and manual inspection.

### Limitations

The initial extraction system uses regular expressions and heuristic context association. It does not reliably distinguish every observation, forecast, threshold, negation or hypothetical claim.

Structured Water Quality Portal records require dedicated field-based extraction. Independent evaluation and failure analysis are planned.

## Interaction 009 — Natural Language Inference

### AI assistance

ChatGPT assisted with understanding natural language inference, premise-hypothesis classification, cross-encoder architectures, joint tokenization, self-attention, softmax probabilities and inference batching.

AI-generated implementation suggestions included a pretrained DistilRoBERTa NLI wrapper, configuration-based label mapping, truncation detection, demonstration scripts and deterministic unit tests.

### Engineering decisions

- Use pretrained DistilRoBERTa as the initial NLI model.
- Read class mappings from the model configuration.
- Support both individual and batched inference.
- Preserve probabilities for all three NLI classes.
- Record input truncation.
- Treat NLI predictions as evidence signals rather than verified scientific conclusions.
- Combine NLI with scientific measurement and context checks in later phases.

### Student verification

Pending local model execution, architecture inspection, demonstration experiments and unit testing.

### Limitations

General-purpose NLI models may struggle with scientific terminology, numerical comparisons, unit conversions, temporal scope and complex negation.

Model confidence is not equivalent to factual correctness. Independent evaluation and claim verification are required.

## Interaction 010 — Knowledge Graph Construction

### AI assistance

ChatGPT assisted with graph theory, directed multigraphs, breadth-first search, adjacency matrices, scientific relationship extraction, entity normalization, graph construction and JSON serialization.

### Engineering decisions

- Use NetworkX MultiDiGraph to preserve parallel evidence relationships.
- Identify entities using their type and canonical name.
- Generate deterministic relationship identifiers using SHA-256.
- Preserve source references, evidence, negation and uncertainty.
- Support dictionary-only and hybrid transformer entity extraction.
- Serialize the graph using NetworkX node-link JSON.

### Student verification

The initial graph foundation passed all 12 deterministic unit tests. Automatic graph construction, relationship extraction quality and graph serialization require further local verification.

### Limitations

Rule-based extraction may produce incorrect or incomplete relationships. Extracted relationships are unverified candidates. Full entity linking, scientific measurement integration and persistent incremental graph updates remain future development tasks.

## Interaction 011 — Knowledge Graph Retrieval and Evaluation

### AI assistance

ChatGPT assisted with entity filtering, scientific relationship validation, measurement graph enrichment, multi-source BFS, graph-based evidence retrieval, PyVis visualization and structural graph evaluation.

### Engineering decisions

- Use entity-type compatibility rules to reject implausible relationship candidates.
- Preserve normalized measurements, dates, locations and source provenance.
- Retrieve original evidence chunks using bounded bidirectional graph traversal.
- Rank graph evidence using entity coverage and graph proximity.
- Generate interactive HTML visualizations for graph inspection.
- Export reproducibly sampled relationships for independent manual annotation.

### Limitations

Rule-based relationships remain unverified candidates. Entity filtering thresholds and ranking weights require experimental validation. Graph connectivity does not establish scientific correctness. Manual review of extracted relationships estimates precision but cannot independently establish recall.

### Student verification

Local execution, graph inspection, manual annotation and unit testing are required before reporting final evaluation results.

## Expanded Dataset and Classification

ChatGPT assisted with scientific literature discovery, download scripts, license filtering, XML extraction, chunking, semantic annotation, AI-assisted labeling, dataset splitting, model training, comparative evaluation, Streamlit integration and documentation.

The student executed the scripts locally, inspected outputs, trained the models and tested the application.

All 600 AI-reviewed passages were annotated with AI assistance. The 508 accepted candidates remain AI-proposed.

A human review dataset of 165 passages was prepared, but independent manual verification was not completed.

No AI-generated labels are claimed to be human-verified.

Final regression test result: 332 tests passed.

## Final AI usage disclosure

### AI tools

ChatGPT was used as an AI-assisted development, learning,
debugging and documentation tool throughout AquaTrace NLP.

### AI-assisted activities

| Activity | AI contribution |
|---|---|
| Project planning | Architecture and implementation guidance |
| Dataset engineering | Source discovery and preprocessing guidance |
| Scientific annotation | Proposed labels and annotation review |
| Classical NLP | TF-IDF and BM25 implementation assistance |
| Transformer models | Model selection and training assistance |
| Knowledge graph | Entity and relationship extraction guidance |
| Retrieval | Fusion, reranking and adaptive routing |
| Scientific reasoning | Claim extraction and verification logic |
| Application | Streamlit implementation assistance |
| Debugging | Error diagnosis and proposed code corrections |
| Evaluation | Benchmark design, metrics and failure analysis |
| Documentation | README and technical documentation drafts |

### Dataset annotation

AI-assisted annotation and review contributed to the expanded
classification dataset containing 508 accepted examples.

These annotations have not received independent human
verification and should not be treated as expert ground truth.

### Evaluation assistance

ChatGPT assisted with:

- Development retrieval relevance judgments.
- Preparation of 60 held-out questions.
- Review of 70 reference evidence associations.
- Preparation of 20 proposed unanswerable questions.
- Preliminary direct answer correctness assessment.
- Retrieval ablation and graph failure analysis.
- Interpretation of classification and resource metrics.

Independent human evaluation remains outstanding.

### Experimental integrity

Experimental metrics were obtained from locally executed
Python scripts and terminal outputs.

Negative results were retained, including:

- Zero known evidence recall for graph retrieval.
- Lower hybrid retrieval recall compared with BM25.
- Zero fully correct direct answers in preliminary review.
- Excessive abstention on answerable questions.

The held-out results were retained without post-test
production-code tuning.

Regression tests were updated to reflect the existing
conservative contradiction verification policy.

### Local validation

The following results were observed locally:

- 335 regression tests passed.
- Dependency compatibility check passed.
- Frozen evaluation snapshot validation passed.
- Scientific extraction processed 76 papers successfully.
- Scientific chunking produced 2557 chunks.

These checks do not establish scientific correctness
or complete fresh-clone reproducibility.

### Responsibility and limitations

AI-generated code, annotations and recommendations may
contain errors, biases and unsupported assumptions.

The student is responsible for reviewing the implementation,
understanding the methods, validating experimental results
and accurately reporting limitations.

AI-assisted evaluation is not equivalent to independent
human or scientific expert verification.
