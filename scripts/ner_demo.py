
from src.language_understanding.ner import (
    EntityExtractor
)


def main():

    extractor = EntityExtractor()

    examples = [

        "NOAA monitors harmful algal blooms "
        "in Lake Erie.",

        "The Environmental Protection Agency "
        "works with the United States Geological "
        "Survey in Ohio.",

        "Researchers measured phosphorus "
        "concentrations in the Maumee River.",

        "The dissolved oxygen concentration "
        "was measured at 7.5 mg/L."
    ]

    for text in examples:

        print("\n" + "=" * 60)

        print("Input:", text)

        entities = extractor.extract(text)

        print("\nExtracted entities:")

        if not entities:
            print("No entities found.")

        for entity in entities:

            print(
                f"{entity['text']:35s}"
                f"{entity['type']:10s}"
                f"{entity['confidence']:.4f}"
            )

            print(
                "Offsets:",
                entity["start"],
                entity["end"]
            )


if __name__ == "__main__":
    main()
