# AquaTrace NLP

An Adaptive Multi-Document Water Quality Investigation and Evidence Verification System.

## Project Overview

AquaTrace NLP is an experimental natural language processing application designed to investigate heterogeneous environmental documents within the sustainability domain.

The project aims to combine adaptive information retrieval, transformer-based language understanding, multi-hop reasoning, context-aware contradiction detection and evidence verification.

## Planned Features

- Multi-format document ingestion: PDF, HTML and CSV.
- Automatic document classification and duplicate detection.
- Named entity and relationship extraction.
- Custom BM25 implementation.
- Semantic and graph-based retrieval.
- Adaptive query routing.
- Multi-document evidence investigation.
- Context-aware contradiction detection.
- Claim verification and evidence-based abstention.
- Quantitative evaluation and resource optimization.

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/YOUR_USERNAME/AquaTrace-NLP.git
cd AquaTrace-NLP
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

## Run Tests

```bash
python -m pytest -v
```

## Dataset

The environmental document corpus is under development. Dataset provenance, access instructions and licensing information will be documented during the dataset engineering phase.

## Current Development Status

Phase 1: Project foundation.

The initial interface, configuration and environment tests are implemented as starter components. Document processing, NLP models, retrieval, reasoning and verification remain under development.

No experimental performance results are claimed at this stage.

## AI Usage

Generative AI assistance is documented in AI_USAGE.md, including significant prompts, generated components, verification activities and corrections.