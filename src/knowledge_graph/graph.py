
import networkx as nx

from collections import deque


class KnowledgeGraph:

    def __init__(self):

        self.graph = nx.MultiDiGraph()

    def add_entity(
        self,
        entity_id,
        entity_type,
        **metadata
    ):

        if not entity_id:
            raise ValueError("Entity ID cannot be empty.")

        if entity_id in self.graph:

            existing_type = self.graph.nodes[
                entity_id
            ]["entity_type"]

            if existing_type != entity_type:

                raise ValueError(
                    f"Conflicting entity types: {entity_id}"
                )

        self.graph.add_node(

            entity_id,

            entity_type=entity_type,

            **metadata
        )

    def add_relationship(
        self,
        subject,
        predicate,
        object_id,
        evidence,
        source,
        **metadata
    ):

        if subject not in self.graph:

            raise ValueError(
                f"Unknown subject: {subject}"
            )

        if object_id not in self.graph:

            raise ValueError(
                f"Unknown object: {object_id}"
            )

        if not evidence.strip():
            raise ValueError("Evidence is required.")

        if not source.strip():
            raise ValueError("Source is required.")

        return self.graph.add_edge(

            subject,

            object_id,

            predicate=predicate,

            evidence=evidence,

            source=source,

            verification_status="unverified",

            **metadata
        )

    def get_entity(self, entity_id):

        if entity_id not in self.graph:
            return None

        return dict(
            self.graph.nodes[entity_id]
        )

    def get_relationships(self, entity_id):

        if entity_id not in self.graph:
            return []

        results = []

        for subject, object_id, key, data in (
            self.graph.out_edges(
                entity_id,
                keys=True,
                data=True
            )
        ):

            results.append({

                "subject": subject,

                "object": object_id,

                "edge_key": key,

                **data
            })

        return results

    def shortest_path(self, source, target):

        try:

            return nx.shortest_path(

                self.graph,

                source=source,

                target=target
            )

        except (
            nx.NetworkXNoPath,
            nx.NodeNotFound
        ):

            return None

    def bfs(self, start, max_depth=2):

        if max_depth < 0:

            raise ValueError(
                "max_depth cannot be negative."
            )

        if start not in self.graph:
            return []

        visited = {start}

        queue = deque([(start, 0)])

        results = []

        while queue:

            node, depth = queue.popleft()

            results.append({

                "entity": node,

                "depth": depth
            })

            if depth >= max_depth:
                continue

            for neighbor in self.graph.successors(node):

                if neighbor not in visited:

                    visited.add(neighbor)

                    queue.append(
                        (neighbor, depth + 1)
                    )

        return results

    def statistics(self):

        return {

            "nodes": self.graph.number_of_nodes(),

            "edges": self.graph.number_of_edges(),

            "directed": self.graph.is_directed(),

            "multigraph": self.graph.is_multigraph(),

            "density": nx.density(self.graph)
        }
