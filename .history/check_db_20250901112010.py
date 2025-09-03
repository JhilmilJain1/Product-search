from pymongo import MongoClient

client = MongoClient('mongodb://localhost:27017/')
db = client['ecommerce_chatbot']

print('Products in database:')
for p in db.products.find({'category': 'Necklaces'}):
    print(f'Name: {p.get("name")}')
    print(f'Image: {p.get("image_url", p.get("image_file"))}')
    print(f'Category: {p.get("category")}')
    print('---')