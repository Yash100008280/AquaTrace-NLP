
import hashlib
import json

from src.knowledge_graph.graph import (
    KnowledgeGraph
)

from src.knowledge_graph.relationship_extractor import (
    RelationshipExtractor
)
from src.knowledge_graph.entity_filter import (
    filter_entities
)

def create_entity_id(entity_type, canonical):

    return f"{entity_type}:{canonical}"


def create_relationship_id(chunk_id, relation):

    identity = [

        chunk_id,

        relation["subject_type"],

        relation["subject"],

        relation["predicate"],

        relation["object_type"],

        relation["object"],

        relation["negated"],

        relation["modality"],

        relation["start"],

        relation["end"]
    ]

    serialized = json.dumps(
        identity,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


class GraphBuilder:

    def __init__(
        self,
        use_transformer=False
    ):

        self.kg = KnowledgeGraph()

        self.relationship_extractor = (
            RelationshipExtractor(
                use_transformer=use_transformer
            )
        )

        self.entity_extractor = (
            self.relationship_extractor.entity_extractor
        )

    def add_entity_mention(
        self,
        entity,
        chunk
    ):

        entity_id = create_entity_id(

            entity["type"],

            entity["canonical"]
        )

        if entity_id not in self.kg.graph:

            self.kg.add_entity(

                entity_id,

                entity["type"],

                canonical=entity["canonical"],

                aliases=[],

                mentions=[]
            )

        node = self.kg.graph.nodes[
            entity_id
        ]

        if entity["text"] not in node["aliases"]:

            node["aliases"].append(
                entity["text"]
            )

        mention = {

            "chunk_id": chunk["chunk_id"],

            "document_id": chunk["document_id"],

            "source_path": chunk["source_path"],

            "locator": chunk["locator"],

            "text": entity["text"],

            "start": entity["start"],

            "end": entity["end"]
        }

        if mention not in node["mentions"]:

            node["mentions"].append(
                mention
            )

        return entity_id

    def add_chunk(self, chunk):

        text = chunk["text"]

        entities = self.entity_extractor.extract(
            text
        )

        entities = filter_entities(entities)

        for entity in entities:

            self.add_entity_mention(
                entity,
                chunk
            )

        relationships = (
            self.relationship_extractor.extract(
                text
            )
        )

        added_edges = 0

        for relation in relationships:

            subject_id = create_entity_id(

                relation["subject_type"],

                relation["subject"]
            )

            object_id = create_entity_id(

                relation["object_type"],

                relation["object"]
            )

            # Sentence-level NER may discover
            # entities missed by chunk-level NER.

            for entity_id, entity_type, canonical in [

                (
                    subject_id,
                    relation["subject_type"],
                    relation["subject"]
                ),

                (
                    object_id,
                    relation["object_type"],
                    relation["object"]
                )
            ]:

                if entity_id not in self.kg.graph:

                    self.kg.add_entity(

                        entity_id,

                        entity_type,

                        canonical=canonical,

                        aliases=[],

                        mentions=[]
                    )

            relationship_id = create_relationship_id(

                chunk["chunk_id"],

                relation
            )

            if self.kg.graph.has_edge(

                subject_id,

                object_id,

                key=relationship_id
            ):

                continue

            self.kg.add_relationship(

                subject_id,

                relation["predicate"],

                object_id,

                evidence=relation["evidence"],

                source=chunk["source_path"],

                key=relationship_id,

                relationship_id=relationship_id,

                chunk_id=chunk["chunk_id"],

                document_id=chunk["document_id"],

                locator=chunk["locator"],

                negated=relation["negated"],

                modality=relation["modality"],

                start=relation["start"],

                end=relation["end"],

                method=relation["method"]
            )

            added_edges += 1

        return {

            "entity_mentions": len(entities),

            "relationships_added": added_edges
        }
