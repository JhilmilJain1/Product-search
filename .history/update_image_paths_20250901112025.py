from pymongo import MongoClient

client = MongoClient('mongodb://localhost:27017/')
db = client['ecommerce_chatbot']

# Update image paths for necklaces
db.products.update_one(
    {"name": "Elegant Gold Chain Necklace"},
    {"$set": {"image_url": "images/Elegant Gold Chain Necklace.jpg"}}
)

db.products.update_one(
    {"name": "Rose Gold Pendant Necklace"},
    {"$set": {"image_url": "images/Rose Gold Pendant Necklace.jpg"}}
)

print('Updated image paths:')
for p in db.products.find({'category': 'Necklaces'}):
    print(f'Name: {p.get("name")}')
    print(f'Image: {p.get("image_url")}')
    print('---')