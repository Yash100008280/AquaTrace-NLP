# AquaTrace NLP

An intelligent multi-document scientific investigation system
for harmful algal blooms (HABs) and water quality.

**Author:** Yash Chinnannavar
**Programme:** M.Sc. Applied Data Science and AI
**University:** SRH University Heidelberg
**Module:** Natural Language Processing

## Project objective

AquaTrace NLP integrates classical NLP, transformer models,
information retrieval, knowledge graphs, numerical reasoning
and evidence-based claim verification.

The system investigates environmental questions using
scientific publications, government reports, web documents
and water-quality measurements.

## Features

- PDF, HTML, CSV and scientific XML processing
- Text normalization, chunking and deduplication
- TF-IDF and BM25 implemented from scratch
- Sentence Transformer embeddings and FAISS indexing
- Fine-tuned DistilBERT document classification
- Hybrid named entity recognition
- Knowledge graph construction and retrieval
- Adaptive query routing
- Reciprocal rank fusion and cross-encoder reranking
- Multi-hop evidence retrieval
- Structured numerical retrieval
- Context-aware contradiction detection
- Natural language inference and claim verification
- Corrective retrieval and evidence-based abstention
- Interactive Streamlit application

## System architecture

    PDF / HTML / CSV / XML
              |
      Document Processing
              |
       Normalized Chunks
              |
      Language Understanding
              |
    BM25 / Semantic / Graph / Structured
              |
       Fusion and Reranking
              |
      Multi-hop Investigation
              |
      Evidence Aggregation
              |
      Claim Verification
              |
    Cited Findings or Abstention
              |
       Streamlit Application

## Dataset

| Source format | Documents | Chunks |
|---|---:|---:|
| Scientific XML | 76 | 2557 |
| PDF | 3 | 520 |
| HTML | 14 | 64 |
| CSV | 1 | 214 |
| Total | 94 | 3355 |

Additional corpus statistics:

- Entity mentions: 49191
- Numerical facts: 283
- Knowledge graph nodes: 4613
- Knowledge graph edges: 496

## Classification

Six environmental categories:

- CAUSES_DRIVERS
- GENERAL_BACKGROUND
- HEALTH_IMPACTS
- MITIGATION_POLICY
- MONITORING_FORECASTING
- WATER_QUALITY

The expanded dataset contains 508 AI-assisted labeled examples,
split by document into 355 training, 80 validation and
73 test examples.

| Model | Validation Macro F1 | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 47.68% | 67.12% | 67.06% |
| Fine-tuned DistilBERT | 61.40% | 68.49% | 64.34% |

DistilBERT was selected using validation macro F1.
The classical baseline achieved higher test macro F1.

## Held-out retrieval results

60 questions, six categories and seven retrieval strategies.

| Strategy | Known Recall@5 | MRR | Mean Latency |
|---|---:|---:|---:|
| BM25 | 76.67% | 0.6894 | 4.51 ms |
| Semantic | 38.33% | 0.2742 | 8.77 ms |
| Graph | 0.00% | 0.0000 | 0.95 ms |
| Hybrid | 65.00% | 0.4606 | 13.39 ms |
| Adaptive | 55.83% | 0.3733 | 11.16 ms |
| Hybrid + Reranker | 71.67% | 0.5411 | 69.65 ms |
| Adaptive + Reranker | 62.50% | 0.4942 | 55.64 ms |

BM25 achieved the strongest held-out known evidence recall.
Additional architectural complexity did not consistently
improve retrieval performance.

Reference evidence judgments are non-exhaustive.

## End-to-end evaluation

| Metric | Result |
|---|---:|
| Answerable questions | 60 |
| Execution errors | 0 |
| Fully correct direct answers | 0 |
| Partially correct direct answers | 10 |
| Not directly correct | 50 |
| Answerable-query abstention | 78.33% |
| Proposed unanswerable-query abstention | 95.00% |
| Mean known citation recall | 56.67% |
| Mean answer latency | 1098.85 ms |
| Maximum observed process RAM | 1784.33 MB |
| Peak allocated GPU memory | 557.00 MB |

Answer correctness assessments are preliminary and AI-assisted.
Independent human verification remains outstanding.

## Installation

The evaluated local environment used:

- Windows
- Python 3.14.4
- NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM
- 16 GB system RAM
- CUDA-enabled PyTorch
- FAISS CPU

Clone the repository:

    git clone https://github.com/Yash100008280/AquaTrace-NLP.git
    cd AquaTrace-NLP

Create a virtual environment:

    python -m venv .venv
    .venv/Scripts/Activate.ps1

Install the evaluated CUDA-enabled PyTorch build:

    python -m pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132

Install the remaining dependencies:

    python -m pip install -r requirements.txt
    python -m pip check

These installation instructions require fresh-environment
verification.

## Data and model preparation

Raw documents, generated indexes and trained model checkpoints
are excluded from Git.

Consult [Data Access](docs/DATA_ACCESS.md) for source manifests,
dataset preparation and reconstruction limitations.

The tracked classification splits can be used to train
the classification models:

    python -m training.train_expanded_tfidf
    python -m training.train_expanded_distilbert

The full investigation application requires the processed
corpus, retrieval indexes, graph and trained model artifacts.

Exact fresh-clone reconstruction has not yet been verified.

## Run the application

After preparing the required data and model artifacts:

    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

Example investigation questions:

- What are the causes of harmful algal blooms?
- What are microcystins?
- Find total phosphorus measurements above 0.1 mg/L in 2021.
- Find dissolved phosphorus below 0.05 mg/L in 2022.

## Testing

    python -m pytest -q

Final local regression result: 335 tests passed.

Validate the frozen evaluation snapshot:

    python -c "from evaluation.heldout.benchmark import validate_snapshot; validate_snapshot()"

Snapshot validation passed in the evaluated environment.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Methodology](docs/METHODOLOGY.md)
- [Data Access](docs/DATA_ACCESS.md)
- [Evaluation](docs/EVALUATION.md)
- [Limitations](docs/LIMITATIONS.md)
- [User Guide](docs/USER_GUIDE.md)
- [Scientific Sources](docs/SCIENTIFIC_SOURCES.md)
- [AI Usage](AI_USAGE.md)

## Evaluation artifacts

- evaluation/heldout/
- evaluation/retrieval_v2/
- outputs/evaluation/expanded/
- outputs/evaluation/final_regression_results.txt

## Responsible use

AquaTrace NLP is an experimental academic prototype.

It is not a validated environmental forecasting, regulatory,
medical or public-health decision-making system.

Scientific interpretations require qualified human review.

## Current limitations

The system demonstrates the implemented NLP techniques but
does not yet achieve reliable direct scientific answering.

Independent benchmark verification, source redistribution
review and exact fresh-clone reproducibility remain incomplete.

Negative experimental results are retained transparently.
