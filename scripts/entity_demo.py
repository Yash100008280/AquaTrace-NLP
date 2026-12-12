
import json

from src.language_understanding.entity_extractor import (
    HybridEntityExtractor
)


def main():

    extractor = HybridEntityExtractor()

    print("\nAquaTrace Hybrid Entity Extraction")

    print("Type 'exit' to stop.")

    while True:

        text = input("\nEnter scientific text: ")

        if text.strip().lower() == "exit":
            break

        if not text.strip():
            continue

        entities = extractor.extract(text)

        print("\nExtracted entities:")

        print(
            json.dumps(
                entities,
                indent=4,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":
    main()
