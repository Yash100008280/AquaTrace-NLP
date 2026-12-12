inputs = self.tokenizer(
    text,
    truncation=True,
    max_length=256,
    return_token_type_ids=False,
    return_tensors="pt"
)