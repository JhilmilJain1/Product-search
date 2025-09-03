from pymongo import MongoClient
from bson import ObjectId
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np

# Connect to MongoDB
client = MongoClient('mongodb://localhost:27017/')
db = client['ecommerce_chatbot']
collection = db['products']

# Load the text search index and product IDs
print("Loading text search index and product IDs...")
text_index = faiss.read_index('text_index.faiss')
with open('product_ids.pkl', 'rb') as f:
    product_ids = pickle.load(f)

print(f"Text index size: {text_index.ntotal}")
print(f"Number of product IDs: {len(product_ids)}")

# Initialize the sentence transformer model
print("\nInitializing sentence transformer model...")
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

def normalize_category(cat: str) -> str:
    """Normalize category name for comparison"""
    if not cat:
        return ""
    cat = cat.lower().strip()
    if cat.endswith('s') and len(cat) > 1:
        cat = cat[:-1]
    return cat

# Test search with category filtering
query = "show me necklaces"
print(f"\nTesting search with query: '{query}'")

# Generate query embedding
query_embedding = sentence_model.encode([query])[0]
query_embedding = query_embedding / np.linalg.norm(query_embedding)

# Search the index with a larger k to account for filtering
k = 10  # Search for more items initially
scores, indices = text_index.search(np.array([query_embedding]).astype('float32'), k)

# Get the category we're looking for
category_filter = normalize_category('Necklaces')
print(f"Looking for category: '{category_filter}'")

# Filter results by category
filtered_results = []
for score, idx in zip(scores[0], indices[0]):
    if idx < len(product_ids):
        product_id = product_ids[idx]
        product = collection.find_one({"_id": ObjectId(product_id)})
        if product:
            product_category = normalize_category(product.get('category', ''))
            print(f"\nChecking product: {product['name']}")
            print(f"Product category: '{product_category}'")
            print(f"Category match: {product_category == category_filter}")
            print(f"Similarity score: {score}")
            
            if product_category == category_filter:
                filtered_results.append({
                    'name': product['name'],
                    'category': product['category'],
                    'similarity_score': float(score)
                })

print(f"\nFound {len(filtered_results)} matching products:")
for result in filtered_results:
    print(f"- {result['name']} ({result['category']}) - Score: {result['similarity_score']}")
