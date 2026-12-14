# AquaTrace NLP

**An Adaptive Multi-Document Water Quality Investigation and Evidence Verification System**

## Project Overview

AquaTrace NLP is an experimental Natural Language Processing system developed for investigating water quality, harmful algal blooms (HABs), cyanobacteria, environmental monitoring and associated health impacts.

The system combines classical NLP, transformer-based language understanding, information retrieval, knowledge graphs, adaptive query routing and evidence verification within an interactive Streamlit application.

## Academic Context

- **Author:** Yash Chinnannavar
- **University:** SRH University Heidelberg
- **Programme:** M.Sc. Applied Data Science & AI
- **Module:** Natural Language Processing
- **Project type:** Individual examination project

## Implemented Features

- PDF, HTML and CSV document ingestion.
- Text preprocessing, chunking and duplicate detection.
- Custom TF-IDF, cosine similarity and BM25 implementations.
- Semantic retrieval using Sentence Transformers and FAISS.
- Supervised classification using Logistic Regression and DistilBERT.
- Hybrid scientific named entity recognition.
- Scientific measurement, unit and temporal context extraction.
- Knowledge graph construction using NetworkX.
- Graph-based retrieval and multi-hop investigation.
- Adaptive query routing and hybrid retrieval.
- Reciprocal rank fusion and cross-encoder reranking.
- Natural Language Inference using DistilRoBERTa.
- Claim extraction, corrective retrieval and evidence verification.
- Context-aware contradiction detection.
- Evidence-based answer generation and abstention.
- Interactive Streamlit application.

## System Architecture

```mermaid
flowchart TD
    A[PDF / HTML / CSV] --> B[Document Ingestion]
    B --> C[Preprocessing and Chunking]
    C --> D[Lexical Index]
    C --> E[Semantic Index]
    C --> F[Entity and Fact Extraction]
    F --> G[Knowledge Graph]
    H[User Query] --> I[Query Analysis]
    I --> J[Adaptive Retrieval]
    D --> J
    E --> J
    G --> J
    J --> K[Rank Fusion and Reranking]
    K --> L[Evidence Aggregation]
    L --> M[Claim Extraction]
    M --> N[Context Checks and NLI Verification]
    N --> O[Evidence Report or Abstention]
    O --> P[Streamlit Interface]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Classical NLP | Custom implementations, scikit-learn |
| Deep learning | PyTorch |
| Transformer models | Hugging Face Transformers |
| Semantic embeddings | Sentence Transformers |
| Vector search | FAISS |
| Knowledge graph | NetworkX |
| Graph visualization | PyVis |
| User interface | Streamlit |
| Data processing | Pandas, NumPy |
| Automated testing | Pytest |

## Dataset

The environmental corpus includes documents and structured records obtained from public environmental and scientific organizations, including EPA, NOAA, USGS and the Water Quality Portal.

| Dataset statistic | Value |
|---|---:|
| Source files | 18 |
| Processed chunks | 800 |
| PDF chunks | 520 |
| CSV chunks | 214 |
| HTML chunks | 66 |
| Exact duplicate chunks | 0 |
| Labeled classification examples | 218 |
| Classification categories | 6 |

### Classification Categories

1. MONITORING_FORECASTING
2. WATER_QUALITY
3. HEALTH_IMPACTS
4. MITIGATION_POLICY
5. GENERAL_BACKGROUND
6. CAUSES_DRIVERS

Dataset provenance and preparation instructions are available in [DATA_ACCESS.md](docs/DATA_ACCESS.md) and `data/download_manifest.csv`.

Raw documents, generated indexes and large model checkpoints are excluded from Git. These resources must be downloaded or regenerated before running the complete investigation pipeline.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Yash100008280/AquaTrace-NLP.git
cd AquaTrace-NLP
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The development environment was tested using Python 3.14.4, PyTorch with CUDA support, 16 GB RAM and an NVIDIA GeForce RTX 4050 Laptop GPU.

Dependency compatibility may vary across operating systems and Python versions. The PyTorch installation must match the target CPU or CUDA environment.

### 4. Prepare the dataset

Follow [DATA_ACCESS.md](docs/DATA_ACCESS.md) to obtain the source documents and regenerate the required processed datasets and retrieval indexes.

Pretrained transformer models may be downloaded during initial execution.

### 5. Launch the application

```bash
python -m streamlit run app.py
```

Open the local Streamlit address displayed in the terminal, normally:

http://localhost:8501

## Example Investigation Queries

- What is microcystin?
- What causes harmful algal blooms in Lake Erie?
- How does agricultural runoff affect water quality?
- What are the health impacts of cyanobacterial toxins?
- How are harmful algal blooms monitored and forecast?

The application retrieves environmental evidence and attempts to verify extracted claims. Unsupported claims are reported as unresolved rather than presented as established facts.

## Experimental Evaluation

### Classification

| Experiment | Model | Validation Accuracy | Macro F1 |
|---|---|---:|---:|
| E1 | TF-IDF + Logistic Regression | 46.67% | 0.4278 |
| E2 | DistilBERT, 3 epochs | 26.67% | 0.0702 |
| E2b | DistilBERT, 8 epochs | 40.00% | 0.1786 |
| E2c | Weighted DistilBERT, 8 epochs | 46.67% | 0.3687 |

The classical baseline achieved the highest observed macro F1. The results are limited by the small validation dataset and class imbalance.

### Retrieval Evaluation at K=20

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| BM25 | 0.6500 | 0.8125 | 0.7222 |
| Semantic | 0.3500 | 0.4375 | 0.3889 |
| Graph | 0.0000 | 0.0000 | 0.0000 |
| Hybrid | 0.7500 | 0.9375 | 0.8333 |
| Adaptive | 0.6500 | 0.8125 | 0.7222 |
| Hybrid + Reranking | 0.7500 | 0.9375 | 0.8333 |
| Adaptive + Reranking | 0.6500 | 0.8125 | 0.7222 |

These retrieval results are based on one annotated evaluation query and must not be interpreted as general retrieval performance.

### Knowledge Graph

| Metric | Value |
|---|---:|
| Nodes | 1,612 |
| Edges | 4 |
| Isolated nodes | 1,604 |
| Missing edge provenance | 0 |
| Self-loops | 0 |

The sparse graph limits relationship-based retrieval and multi-hop reasoning.

### Evidence Verification Case Study

For the question "What is microcystin?", standard verification produced two supported claims, one unresolved claim and one cited source.

The independent-source verification configuration abstained because sufficient corroborating evidence was not found.

This case study demonstrates verification and abstention behavior, not general factual accuracy.

## Automated Testing

Run the test suite:

```bash
python -m pytest -q --tb=short
```

Final recorded regression result:

```text
332 passed in 9.57s
```

All existing automated tests passed on the development machine on 14 December 2026.

The recorded output is available in `outputs/evaluation/final_test_results.txt`.

## Repository Structure

```text
AquaTrace-NLP/
├── configs/
├── data/
├── docs/
├── evaluation/
├── experiments/
├── outputs/
├── scripts/
├── src/
├── tests/
├── training/
├── .gitignore
├── AI_USAGE.md
├── app.py
├── README.md
└── requirements.txt
```

## Technical Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Methodology](docs/METHODOLOGY.md)
- [Dataset Access](docs/DATA_ACCESS.md)
- [Experimental Evaluation](docs/EVALUATION.md)
- [Limitations](docs/LIMITATIONS.md)
- [User Guide](docs/USER_GUIDE.md)

## Limitations

- Limited labeled classification data and class imbalance.
- Retrieval evaluation based on one annotated query.
- Sparse knowledge graph connectivity.
- Incomplete scientific relationship extraction.
- Limited numerical claim verification.
- General-purpose transformer models may misunderstand scientific terminology.
- Independent source corroboration is not always available.
- NLI confidence does not guarantee factual correctness.
- Fresh-clone reproducibility has not been independently verified.

AquaTrace NLP is an academic research prototype, not a validated environmental monitoring or public health decision-support system.

## AI Usage Declaration

ChatGPT was used for conceptual learning, architecture planning, implementation assistance, debugging, test development and documentation.

AI-assisted contributions, engineering decisions, verification activities and limitations are documented in [AI_USAGE.md](AI_USAGE.md).

## Project Status

The planned implementation phases have been developed, the application has been tested locally, and the existing automated regression suite passes.

Experimental limitations and remaining reproducibility requirements are explicitly documented.

## Acknowledgements

SRH University Heidelberg, NLP course materials, EPA, NOAA, USGS, the Water Quality Portal and the open-source NLP community.
## Expanded Scientific Classification

### Dataset

| Statistic | Value |
|---|---:|
| Scientific papers | 76 |
| Extracted sections | 1251 |
| Scientific chunks | 2557 |
| AI-reviewed passages | 600 |
| Accepted candidates | 508 |
| Training samples | 355 |
| Validation samples | 80 |
| Test samples | 73 |
| Document ID leakage | 0 |
| Chunk ID leakage | 0 |

### Expanded Model Results

| Model | Validation Accuracy | Validation Macro F1 | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 60.00% | 0.4768 | 67.12% | 0.6706 |
| DistilBERT | 63.75% | 0.6140 | 68.49% | 0.6434 |

DistilBERT was selected using validation macro F1.
The best checkpoint was obtained at epoch 3.

### Reproduce Classification Experiments

With the expanded candidate dataset available, run:

    python -m scripts.prepare_expanded_dataset
    python -m training.train_expanded_tfidf
    python -m training.train_expanded_distilbert
    python -m scripts.compare_expanded_models

### Run the Application

    python -m streamlit run app.py

Select Scientific Investigation or Passage Classification
from the sidebar.

Both TF-IDF and DistilBERT classifiers are supported.
Model checkpoints must be generated locally.

### Scientific Limitations

The expanded dataset uses AI-proposed reference labels.
Independent human verification was not completed.

Reported metrics measure agreement with AI-proposed labels,
not independently established scientific accuracy.

The 50 percent low-confidence warning threshold is heuristic.

Scientific source attribution:
[SCIENTIFIC_SOURCES.md](docs/SCIENTIFIC_SOURCES.md).

Final regression testing: 332 tests passed in 9.70 seconds.
