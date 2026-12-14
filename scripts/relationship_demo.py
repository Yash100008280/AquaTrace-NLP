
import json

from src.knowledge_graph.relationship_extractor import (
    RelationshipExtractor
)


def main():

    extractor = RelationshipExtractor()

    print("\nAquaTrace Relationship Extraction")
    print("Type 'exit' to stop.")

    while True:

        text = input(
            "\nEnter scientific text: "
        ).strip()

        if text.lower() == "exit":
            break

        if not text:
            continue

        relationships = extractor.extract(text)

        print("\nExtracted relationships:")

        print(
            json.dumps(
                relationships,
                indent=4,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":

    main()
