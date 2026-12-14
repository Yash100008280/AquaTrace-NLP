
import json

from collections import deque
from pathlib import Path

from src.knowledge_graph.graph_storage import (
    load_graph
)

from src.knowledge_graph.graph_builder import (
    create_entity_id
)

from src.language_understanding.entity_extractor import (
    HybridEntityExtractor
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"


class GraphRetriever:

    def __init__(
        self,
        kg=None,
        chunks=None,
        use_transformer=False
    ):

        if kg is None:

            kg = load_graph(
                DATA / "knowledge_graph_enriched.json"
            )

        self.kg = kg

        self.graph = kg.graph

        self.entity_extractor = HybridEntityExtractor(
            use_transformer=use_transformer
        )

        if chunks is None:

            chunks = self.load_chunks()

        self.chunks = {
            chunk["chunk_id"]: chunk
            for chunk in chunks
        }

    @staticmethod
    def load_chunks():

        with (DATA / "chunks.jsonl").open(
            "r",
            encoding="utf-8"
        ) as file:

            return [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    def link_query_entities(self, query):

        entities = self.entity_extractor.extract(
            query
        )

        linked = []

        for entity in entities:

            entity_id = create_entity_id(
                entity["type"],
                entity["canonical"]
            )

            if entity_id in self.graph:

                if entity_id not in linked:

                    linked.append(entity_id)

        return linked

    def traverse(self, seeds, max_depth=2):

        if max_depth < 0:

            raise ValueError(
                "max_depth cannot be negative."
            )

        distances = {
            seed: 0
            for seed in seeds
            if seed in self.graph
        }

        queue = deque(
            distances.keys()
        )

        while queue:

            node = queue.popleft()

            depth = distances[node]

            if depth >= max_depth:
                continue

            neighbors = set(
                self.graph.successors(node)
            )

            neighbors.update(
                self.graph.predecessors(node)
            )

            for neighbor in sorted(neighbors):

                if neighbor not in distances:

                    distances[neighbor] = depth + 1

                    queue.append(neighbor)

        return distances

    @staticmethod
    def calculate_score(
        matched_entities,
        total_entities,
        distance,
        alpha=0.6
    ):

        if total_entities == 0:
            return 0.0

        coverage = (
            matched_entities / total_entities
        )

        proximity = 1 / (1 + distance)

        return (
            alpha * coverage
            + (1 - alpha) * proximity
        )

    def search(
        self,
        query,
        top_k=5,
        max_depth=2,
        alpha=0.6
    ):

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive."
            )

        if max_depth < 0:

            raise ValueError(
                "max_depth cannot be negative."
            )

        if not 0 <= alpha <= 1:

            raise ValueError(
                "alpha must be between 0 and 1."
            )

        if not query.strip():
            return []

        seeds = self.link_query_entities(
            query
        )

        if not seeds:
            return []

        distances = self.traverse(
            seeds,
            max_depth=max_depth
        )

        candidates = {}

        seen_edges = set()

        for node in distances:

            edges = list(
                self.graph.out_edges(
                    node,
                    keys=True,
                    data=True
                )
            )

            edges.extend(
                self.graph.in_edges(
                    node,
                    keys=True,
                    data=True
                )
            )

            for subject, object_id, key, data in edges:

                edge_id = (
                    subject,
                    object_id,
                    key
                )

                if edge_id in seen_edges:
                    continue

                seen_edges.add(edge_id)

                # Both endpoints must be within
                # the requested traversal depth.
                if (
                    subject not in distances
                    or object_id not in distances
                ):
                    continue

                chunk_id = data.get(
                    "chunk_id"
                )

                if chunk_id not in self.chunks:
                    continue

                distance = min(
                    distances[subject],
                    distances[object_id]
                )

                if chunk_id not in candidates:

                    candidates[chunk_id] = {

                        "entities": set(),

                        "distance": distance,

                        "relationships": []
                    }

                candidate = candidates[chunk_id]

                candidate["entities"].update(
                    [subject, object_id]
                )

                candidate["distance"] = min(
                    candidate["distance"],
                    distance
                )

                candidate["relationships"].append({

                    "subject": subject,

                    "object": object_id,

                    "predicate": data["predicate"],

                    "evidence": data["evidence"],

                    "source": data.get("source"),

                    "locator": data.get("locator"),

                    "negated": data.get("negated"),

                    "modality": data.get("modality"),

                    "verification_status": data.get(
                        "verification_status",
                        "unverified"
                    )
                })

        results = []

        seed_set = set(seeds)

        for chunk_id, candidate in candidates.items():

            matched = seed_set.intersection(
                candidate["entities"]
            )

            score = self.calculate_score(

                matched_entities=len(matched),

                total_entities=len(seeds),

                distance=candidate["distance"],

                alpha=alpha
            )

            results.append({

                **self.chunks[chunk_id],

                "score": score,

                "retrieval_method": "graph",

                "graph_distance": candidate["distance"],

                "matched_entities": sorted(matched),

                "query_entities": seeds,

                "relationships": candidate["relationships"]
            })

        results.sort(
            key=lambda result: (
                -result["score"],
                result["chunk_id"]
            )
        )

        return results[:top_k]
