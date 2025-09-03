from pymongo import MongoClient
from bson import ObjectId

# Connect to MongoDB
client = MongoClient('mongodb://localhost:27017/')
db = client['ecommerce_chatbot']
products_collection = db['products']

# Update all necklace products to ensure proper image_url formatting
necklace_products = products_collection.find({'category': {'$regex': 'necklace', '$options': 'i'}})

for product in necklace_products:
    if 'image_file' in product and ('image_url' not in product or not product['image_url'].startswith('images/')):
        image_url = f"images/{product['image_file']}"
        products_collection.update_one(
            {'_id': product['_id']},
            {'$set': {'image_url': image_url}}
        )
        print(f"Updated {product['name']} with image_url: {image_url}")

# Verify the updates
updated_necklaces = products_collection.find({'category': {'$regex': 'necklace', '$options': 'i'}})
print('\nVerifying necklace products after update:')
for product in updated_necklaces:
    print(f"Name: {product['name']}")
    print(f"Category: {product['category']}")
    print(f"Image URL: {product.get('image_url', 'Not set')}")
    print(f"Image File: {product.get('image_file', 'Not set')}\n")