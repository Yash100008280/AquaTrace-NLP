
import torch

from transformers import AutoTokenizer


MODEL_NAME = "distilbert-base-uncased"


def main():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    text = (
        "The dissolved oxygen concentration "
        "was measured at 7.5 mg/L."
    )

    tokens = tokenizer.tokenize(text)

    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=32,
        return_tensors="pt"
    )

    print("Original text:")
    print(text)

    print("\nWordPiece tokens:")
    print(tokens)

    print("\nVocabulary size:")
    print(tokenizer.vocab_size)

    print("\nInput IDs:")
    print(encoded["input_ids"])

    print("\nAttention mask:")
    print(encoded["attention_mask"])

    print("\nDecoded tokens:")

    decoded_tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"][0].tolist()
    )

    for token, token_id, mask in zip(
        decoded_tokens,
        encoded["input_ids"][0],
        encoded["attention_mask"][0]
    ):

        print(
            f"{token:20s}"
            f"ID: {token_id.item():6d} "
            f"Mask: {mask.item()}"
        )

    print("\nInput tensor shape:")
    print(encoded["input_ids"].shape)


if __name__ == "__main__":

    main()
