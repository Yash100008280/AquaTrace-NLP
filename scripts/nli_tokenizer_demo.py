
from src.language_understanding.nli import (
    InferenceModel
)


def main():

    model = InferenceModel()

    premise = (
        "Phosphorus promotes harmful algal blooms."
    )

    hypothesis = (
        "Phosphorus does not promote harmful algal blooms."
    )

    inputs = model.tokenizer(

        premise,

        hypothesis,

        truncation=True,

        max_length=512,

        return_tensors="pt",

        return_token_type_ids=False
    )

    ids = inputs["input_ids"][0].tolist()

    tokens = model.tokenizer.convert_ids_to_tokens(
        ids
    )

    print("\nMODEL CONFIGURATION")

    print(
        "Model type:",
        model.model.config.model_type
    )

    print(
        "Hidden size:",
        model.model.config.hidden_size
    )

    print(
        "Transformer layers:",
        model.model.config.num_hidden_layers
    )

    print(
        "Attention heads:",
        model.model.config.num_attention_heads
    )

    print("\nTOKENIZATION")

    print("Premise:", premise)

    print("Hypothesis:", hypothesis)

    print("Input shape:", inputs["input_ids"].shape)

    print("\nPosition | Token | Token ID")

    for index, (token, token_id) in enumerate(
        zip(tokens, ids)
    ):

        print(
            f"{index:8d} | "
            f"{token:20s} | "
            f"{token_id}"
        )

    print("\nNLI PREDICTION")

    print(
        model.compare(
            premise,
            hypothesis
        )
    )


if __name__ == "__main__":

    main()
