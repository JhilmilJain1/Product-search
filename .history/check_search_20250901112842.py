import faiss
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the text search index and product IDs
print("Loading text search index and product IDs...")
text_index = faiss.read_index('text_index.faiss')
with open('product_ids.pkl', 'rb') as f:
    product_ids = pickle.load(f)

print(f"Text index size: {text_index.ntotal}")
print(f"Number of product IDs: {len(product_ids)}")
print(f"Product IDs: {product_ids}")

# Initialize the sentence transformer model
print("\nInitializing sentence transformer model...")
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

# Test search for necklaces
query = "show me necklaces"
print(f"\nTesting search with query: '{query}'")

# Generate query embedding
query_embedding = sentence_model.encode([query])[0]
query_embedding = query_embedding / np.linalg.norm(query_embedding)

# Search the index
k = 3  # Number of results to return
scores, indices = text_index.search(np.array([query_embedding]).astype('float32'), k)

print(f"\nSearch results:")
print(f"Scores: {scores[0]}")
print(f"Indices: {indices[0]}")
print(f"Corresponding product IDs: {[product_ids[i] for i in indices[0] if i < len(product_ids)]}")