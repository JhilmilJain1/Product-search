from pymongo import MongoClient
from bson import ObjectId

def normalize_category(cat: str) -> str:
    """Normalize category name for comparison"""
    if not cat:
        return ""
    # Convert to lowercase, remove any extra whitespace, and singularize
    cat = cat.lower().strip()
    if cat.endswith('s') and len(cat) > 1:
        cat = cat[:-1]
    return cat

# Connect to MongoDB
client = MongoClient('mongodb://localhost:27017/')
db = client['ecommerce_chatbot']
collection = db['products']

# Test category normalization
print("Testing category normalization...")
test_categories = ['Necklaces', 'necklace', 'NECKLACE', ' necklaces ', 'Necklace']
for cat in test_categories:
    print(f"Original: '{cat}' -> Normalized: '{normalize_category(cat)}'")

# Test category matching with database
print("\nTesting category matching with database...")
query_category = normalize_category('necklaces')
print(f"Normalized query category: '{query_category}'")

# Find products and test category matching
products = collection.find({'category': 'Necklaces'})
for product in products:
    db_category = normalize_category(product['category'])
    print(f"\nProduct: {product['name']}")
    print(f"Original category: '{product['category']}'")
    print(f"Normalized category: '{db_category}'")
    print(f"Categories match: {db_category == query_category}")