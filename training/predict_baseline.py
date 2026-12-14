
import joblib

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "baseline.joblib"


def main():

    model = joblib.load(MODEL_PATH)

    print("AquaTrace NLP Baseline Classifier")

    print("Type 'exit' to quit.")

    while True:

        text = input("\nEnter text: ").strip()

        if text.lower() == "exit":
            break

        if not text:
            continue

        prediction = model.predict([text])[0]

        probabilities = model.predict_proba(
            [text]
        )[0]

        classes = model.classes_

        ranked = sorted(
            zip(classes, probabilities),
            key=lambda item: item[1],
            reverse=True
        )

        print("\nPredicted category:", prediction)

        print("\nClass probabilities:")

        for label, probability in ranked:

            print(
                f"{label:25s}"
                f"{probability * 100:.2f}%"
            )


if __name__ == "__main__":

    main()
