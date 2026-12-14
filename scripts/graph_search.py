
import time

from src.knowledge_graph.graph_retriever import (
    GraphRetriever
)


def main():

    retriever = GraphRetriever()

    print("\nAquaTrace Graph Retrieval")

    print("Type 'exit' to stop.")

    while True:

        query = input("\nQuery: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        seeds = retriever.link_query_entities(
            query
        )

        print("\nLINKED ENTITIES")

        for seed in seeds:

            print(seed)

        if not seeds:

            print("No matching graph entities.")

            continue

        start = time.perf_counter()

        results = retriever.search(

            query,

            top_k=5,

            max_depth=2
        )

        elapsed = time.perf_counter() - start

        print(
            f"\nRetrieved {len(results)} chunks"
        )

        print(
            f"Retrieval time: {elapsed * 1000:.3f} ms"
        )

        for rank, result in enumerate(
            results,
            start=1
        ):

            print("\n" + "=" * 60)

            print("Rank:", rank)

            print(
                "Score:",
                round(result["score"], 4)
            )

            print(
                "Source:",
                result["source_path"]
            )

            print(
                "Locator:",
                result["locator"]
            )

            print(
                "Graph distance:",
                result["graph_distance"]
            )

            print("\nRELATIONSHIPS")

            for relation in result["relationships"]:

                print(

                    relation["subject"],

                    "--" + relation["predicate"] + "-->",

                    relation["object"]
                )

                print(
                    "Negated:",
                    relation["negated"]
                )

                print(
                    "Evidence:",
                    relation["evidence"]
                )

            print("\nORIGINAL CHUNK")

            print(result["text"][:500])


if __name__ == "__main__":

    main()
