from pymongo import MongoClient
from bson import ObjectId

# Connect to MongoDB
client = MongoClient('mongodb://localhost:27017/')
db = client['ecommerce_chatbot']
collection = db['products']

# Product IDs from the search results
product_ids = [
    '68b535b61e66e7a90d35fd11',  # First result
    '68b535b71e66e7a90d35fd15',  # Second result
    '68b535b71e66e7a90d35fd14'   # Third result
]

print("Checking products from search results...\n")

for pid in product_ids:
    product = collection.find_one({'_id': ObjectId(pid)})
    if product:
        print(f"Product ID: {pid}")
        print(f"Name: {product['name']}")
        print(f"Category: {product['category']}")
        print(f"Image URL: {product.get('image_url', 'Not set')}")
        print(f"Text Embedding: {'Present' if 'text_embedding' in product else 'Missing'}")
        print('---')
    else:
        print(f"Product {pid} not found in database")
        print('---')