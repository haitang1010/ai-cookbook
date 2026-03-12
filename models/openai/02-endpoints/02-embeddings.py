from openai import OpenAI
import numpy as np

client = OpenAI()

# --------------------------------------------------------------
# Generate an embedding for a single text
# --------------------------------------------------------------

response = client.embeddings.create(
    model="text-embedding-3-small",
    input="The food was delicious and the waiter was very friendly.",
)

embedding = response.data[0].embedding
print(f"Embedding dimension: {len(embedding)}")
print(f"First 5 values: {embedding[:5]}")

# --------------------------------------------------------------
# Compare similarity between texts using cosine similarity
# --------------------------------------------------------------


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


texts = [
    "I love programming in Python",
    "Python is my favorite coding language",
    "The weather is sunny today",
]

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts,
)

embeddings = [item.embedding for item in response.data]

# Similar texts should have higher cosine similarity
sim_01 = cosine_similarity(embeddings[0], embeddings[1])
sim_02 = cosine_similarity(embeddings[0], embeddings[2])

print(f"Similarity (programming vs coding): {sim_01:.4f}")
print(f"Similarity (programming vs weather): {sim_02:.4f}")

# --------------------------------------------------------------
# Simple semantic search
# --------------------------------------------------------------

documents = [
    "Python is a versatile programming language.",
    "Machine learning models require training data.",
    "The Eiffel Tower is located in Paris, France.",
    "Neural networks are inspired by biological brains.",
    "The Great Wall of China is visible from space.",
]

query = "How do AI models learn?"

# Embed all documents and the query
doc_response = client.embeddings.create(
    model="text-embedding-3-small",
    input=documents,
)
query_response = client.embeddings.create(
    model="text-embedding-3-small",
    input=query,
)

doc_embeddings = [item.embedding for item in doc_response.data]
query_embedding = query_response.data[0].embedding

# Rank documents by similarity to the query
similarities = [cosine_similarity(query_embedding, doc_emb) for doc_emb in doc_embeddings]

ranked = sorted(zip(documents, similarities), key=lambda x: x[1], reverse=True)

print("\nSearch results for:", query)
for doc, score in ranked:
    print(f"  {score:.4f} | {doc}")
