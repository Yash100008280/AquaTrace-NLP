
import json

from src.language_understanding.fact_extractor import (
    ScientificFactExtractor
)


def main():

    extractor = ScientificFactExtractor(
        use_transformer=False
    )

    print("\nAquaTrace Scientific Measurement Extraction")

    print("Type 'exit' to stop.")

    while True:

        text = input("\nEnter scientific text: ")

        if text.strip().lower() == "exit":
            break

        if not text.strip():
            continue

        facts = extractor.extract(text)

        print("\nExtracted measurement candidates:")

        print(

            json.dumps(
                facts,
                indent=4,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":

    main()
