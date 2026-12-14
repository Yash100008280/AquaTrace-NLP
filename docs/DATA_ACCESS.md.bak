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
