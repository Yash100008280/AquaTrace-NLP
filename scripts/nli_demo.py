
import json
import time

import torch

from src.language_understanding.nli import (
    InferenceModel
)


def main():

    model = InferenceModel()

    print("\nAquaTrace Natural Language Inference")

    print("Type 'exit' to stop.")

    while True:

        premise = input(
            "\nEnter premise: "
        ).strip()

        if premise.lower() == "exit":
            break

        if not premise:
            continue

        hypothesis = input(
            "Enter hypothesis: "
        ).strip()

        if hypothesis.lower() == "exit":
            break

        if not hypothesis:
            continue

        if model.device.type == "cuda":

            torch.cuda.synchronize()

        start = time.perf_counter()

        result = model.compare(
            premise,
            hypothesis
        )

        if model.device.type == "cuda":

            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        print("\nNLI RESULT")

        print(

            json.dumps(

                result,

                indent=4,

                ensure_ascii=False
            )
        )

        print(

            "Inference time:",

            round(elapsed * 1000, 2),

            "ms"
        )


if __name__ == "__main__":

    main()
