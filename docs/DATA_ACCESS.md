# Data access and rebuilding

The corpus uses environmental PDF and HTML documents and a Water Quality Portal CSV. Consult `data/download_manifest.csv` for recorded source URLs and checksums, and `data/provenance.csv` for available provenance and rights review status. These records are not a guarantee of redistribution permission. Review source terms before publishing raw text or text-containing annotations.

From the repository root in the activated environment:

```powershell
python -m scripts.download_documents
```

The downloader covers its configured web documents, not necessarily every file in the evaluated corpus. Obtain the Water Quality Portal results CSV separately from https://www.waterqualitydata.us/ and save it as `data/raw/csv/result.csv`. The original intended selection was Lake Erie / selected Maumee River monitoring stations, United States, 2020–2023, phosphorus, nitrogen and chlorophyll-a, results with measurement information. Exact station IDs, filters and original export metadata have not been confirmed; recover these from the original download before claiming exact reproducibility. Compare downloaded files with the manifest and restore any missing original sources from their recorded URLs where permitted. Web content may change.

```powershell
python -m src.ingestion.pipeline
python -m src.preprocessing.pipeline
python -m src.retrieval.build_index --index-type flat
python -m src.retrieval.build_index --index-type hnsw
python -m src.language_understanding.entity_pipeline
python -m src.language_understanding.fact_pipeline
python -m src.knowledge_graph.graph_pipeline --transformer
python -m src.knowledge_graph.graph_enrichment
```

These entry points were inspected in the earlier source snapshot; the full fresh-clone rebuild has not been executed. Use a clean processed-data directory for a fresh rebuild, since ingestion can append to existing documents. Back up existing outputs first. Verify counts with `python -m training.analyze_dataset`. Graph construction options and changed sources can alter results. Classification annotations and saved train/validation/test splits should be retained where redistribution permits; otherwise supply lawful access instructions. Do not silently regenerate splits and compare them as if identical.

## Expanded scientific corpus

The final evaluated corpus contains 3,355 chunks from 94 sources.

| Format | Sources | Chunks |
|---|---:|---:|
| XML | 76 | 2557 |
| PDF | 3 | 520 |
| HTML | 14 | 64 |
| CSV | 1 | 214 |
| Total | 94 | 3355 |

### Scientific data access

Scientific source manifests are available in:

- data/provenance/scientific_papers.csv
- data/provenance/paper_download_manifest.csv

Both tracked manifests match their original local copies
according to SHA-256 verification.

Download the exact XML articles using the recorded download
URLs and verify their SHA-256 checksums.

Restore the manifests to their expected locations under data/.

The scientific reconstruction scripts are:

- scripts/extract_papers.py
- scripts/chunk_papers.py

Local reconstruction successfully processed 76 papers,
1251 sections and 2557 scientific chunks without failures.

Scientific chunking uses 250 words, 50 words of overlap,
a minimum of 30 words and normalized-text SHA-256 deduplication.

### Classification dataset

The tracked expanded classification dataset contains:

- Training: 355 examples
- Validation: 80 examples
- Testing: 73 examples
- Total: 508 examples

Annotations are AI-assisted and not independently human verified.

### Reproducibility limitations

The final corpus additionally requires schema normalization,
merging and targeted HTML cleaning.

Exact end-to-end reconstruction in a fresh clone remains unverified.

Do not overwrite the frozen corpus by rerunning the original
preprocessing pipeline.

Source attribution is documented in docs/SCIENTIFIC_SOURCES.md.
Redistribution permissions require review before publication.

Local validation results:

- Dependency check: PASS
- Regression tests: 335 passed
- Frozen snapshot validation: PASS


## Additional legacy source references

| Local file | Source reference |
|---|---|
| ofr20161174_revised.pdf | https://doi.org/10.3133/ofr20161174 |
| sir20245022.pdf | https://doi.org/10.3133/sir20245022 |
| result.csv | https://www.waterqualitydata.us/ |

The EPA 2025 Milestone Report PDF was created in June 2026.

USGS and other federal government publications are generally
public domain, except separately copyrighted material.

Source references do not establish blanket redistribution
permission. Exact CSV download parameters, individual rights
exceptions and byte-identical reconstruction remain unverified.

## Frozen Evaluation Dataset Availability

The final corpus contains 3,355 chunks from 94 sources.

- 76 scientific XML sources have recorded CC BY 4.0 licenses.
- 18 legacy government and water-quality sources lack explicit license metadata.
- Third-party content and redistribution exceptions have not been fully reviewed.

The following frozen files are retained locally pending redistribution review:

- evaluation/heldout/heldout_questions.csv
- evaluation/heldout/human_review.csv
- evaluation/heldout/reference_evidence.csv
- evaluation/retrieval_v2/relevance_preliminary.csv
- data/processed/chunks.jsonl
- data/processed/facts.jsonl

All local frozen source and dataset hashes were verified successfully.
A clean Windows Git checkout reproduced all 78 evaluated source-file hashes
and all packaged evaluation dependency hashes.

Exact end-to-end reconstruction from public sources has not been verified.
Consequently, the repository alone cannot currently reproduce the complete
frozen evaluation.

Independent human verification remains incomplete.
