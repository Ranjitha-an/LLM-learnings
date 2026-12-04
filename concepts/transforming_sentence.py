from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Input sentence
sentence = "I love learning Artificial Intelligence"

# Generate embedding
embedding = model.encode(sentence)

print(embedding)
print("Dimensions:", len(embedding))