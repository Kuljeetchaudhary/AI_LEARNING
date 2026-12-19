import os
from sentence_transformers import SentenceTransformer

# Load a pre-trained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample sentences
sentences = [
    "I love programming.",
    "I enjoy coding.",
    "The weather is beautiful today."
]

# Convert sentences into embeddings
embeddings = model.encode(sentences)

# Display results
for sentence, embedding in zip(sentences, embeddings):
    print("\nSentence:", sentence)
    print("Embedding:", embedding)
    print("Vector dimensions:", len(embedding))
