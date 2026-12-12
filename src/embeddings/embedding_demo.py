
from src.embeddings.encoder import EmbeddingModel


model = EmbeddingModel()

sentences = [
    "Phosphorus causes harmful algal blooms.",
    "Nutrient enrichment promotes cyanobacterial growth.",
    "Python is a programming language."
]

embeddings = model.encode(sentences)

print("\nEmbedding shape:")
print(embeddings.shape)

print("\nFirst ten dimensions:")
print(embeddings[0][:10])

print("\nCosine similarity matrix:")
print(embeddings @ embeddings.T)
