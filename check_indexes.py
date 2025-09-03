import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

print('Loading text model...')
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

print('\nLoading FAISS indexes...')
try:
    text_index = faiss.read_index('text_index.faiss')
    with open('product_ids.pkl', 'rb') as f:
        product_ids = pickle.load(f)
    print(f'Text index size: {text_index.ntotal}')
    print(f'Product IDs: {len(product_ids)}')
    
    print('\nTesting search...')
    query = 'show me necklaces'
    query_embedding = sentence_model.encode([query])[0]
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    
    k = 5
    scores, indices = text_index.search(
        np.array([query_embedding]).astype('float32'), 
        min(k * 3, len(product_ids))
    )
    
    print(f'Search scores: {scores}')
    print(f'Search indices: {indices}')
    
except Exception as e:
    print(f'Error: {e}')