# Architecture

```mermaid
flowchart TD
 A[PDF HTML CSV] --> B[Ingestion and provenance]
 B --> C[Preprocessing and chunks]
 C --> D[BM25 and FAISS indexes]
 C --> E[Entities and measurements]
 E --> F[Knowledge graph]
 Q[Scientific query] --> G[Query analysis and routing]
 D --> H[Retrieval and rank fusion]
 F --> H
 G --> H
 H --> I[Reranking and evidence aggregation]
 I --> J[Claim extraction and decomposition]
 J --> K[Separate evidence retrieval and context checks]
 K --> L[NLI and corrective verification]
 L --> M[Report, citations and abstention]
 M --> N[Streamlit]
```

The classification experiments form a separate supervised learning workflow. They should not be assumed to control every retrieval decision. The system uses source paths, chunk identifiers and locators for evidence traceability. The graph is a candidate relationship store, not a validated scientific ontology. The verification stage distinguishes original-source reuse from different-file corroboration. Different files are not necessarily independent scientific studies.
