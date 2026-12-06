import numpy as np
from sentence_transformers import SentenceTransformer

PASSAGES = [
    "Safety Stock = Z-score * sqrt(lead_time) * avg_daily_demand",
    "Reorder Point = (avg_daily_demand * lead_time) + safety_stock",
    "Electronics: lead times 14-30 days, high obsolescence risk.",
    "Pharma: strict FIFO, 99%+ service level, expiry management.",
    "FMCG: short lead times 3-7 days, high steady demand.",
    "ABC Analysis: A-items need tight control, C-items tolerate bulk orders.",
]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Embedding passages...")
passage_vectors = model.encode(PASSAGES, normalize_embeddings=True)

def top_k(query: str, k: int = 3) -> list[tuple[float, str]]:
    qv = model.encode(query, normalize_embeddings=True)
    scores = passage_vectors @ qv          # @ is the matrix multiplication operator in Python (NumPy).
    # It is equivalent to np.dot(passage_vectors, qv)
    # scores = np.dot(passage_vectors, qv)
    ranked = np.argsort(scores)[::-1][:k]
    # np.argsort(scores) returns the indices that would sort the scores in ascending order
    # [::-1] reverses the list to get the indices in descending order
    # [:k] takes the top k indices
    
    return [(float(scores[i]), PASSAGES[i]) for i in ranked]

queries = [
    "How do I calculate safety stock?",
    "What should I know about electronics inventory?",
    "Tell me about demand patterns for consumer goods.",
]

for query in queries:
    print(f"\nQuery: {query}")
    top_k_value = top_k(query) # returns a list of tuples (score, passage) for top 3 in descending order of similarity
    for score, passage in top_k_value: # print the score and passage
        print(f"  {score:.3f}  {passage}")

