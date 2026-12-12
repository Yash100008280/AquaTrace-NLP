
def chunk_text(
    text: str,
    chunk_size: int = 256,
    overlap: int = 40
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid overlap")

    words = text.split()

    chunks = []

    stride = chunk_size - overlap

    for start in range(0, len(words), stride):

        end = min(start + chunk_size, len(words))

        chunks.append({
            "text": " ".join(words[start:end]),
            "start_word": start,
            "end_word": end
        })

        if end == len(words):
            break

    return chunks
