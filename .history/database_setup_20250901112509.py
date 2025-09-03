import pymongo
from pymongo import MongoClient
from bson import ObjectId
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import json
from datetime import datetime
import requests
from io import BytesIO
from PIL import Image
import torch
import os
import base64

# MongoDB connection
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "ecommerce_chatbot"
COLLECTION_NAME = "products"

# Initialize AI models
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load CLIP model with fallback
USE_CLIP = False
clip_model = None
clip_preprocess = None

try:
    import clip
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
    print("CLIP model loaded successfully")
    USE_CLIP = True
except ImportError:
    print("CLIP not installed, using fallback method")
except Exception as e:
    print(f"Error loading CLIP model: {e}")

def setup_database():
    """Initialize MongoDB database and create indexes"""
    try:
        client = MongoClient(MONGO_URI)
        # Test connection
        client.admin.command('ping')
        
        db = client[DB_NAME]
        collection = db[COLLECTION_NAME]
        
        # Create text indexes for faster queries
        try:
            collection.create_index([("name", "text"), ("description", "text"), ("category", "text")])
            collection.create_index("category")
            collection.create_index("price")
            collection.create_index("availability")
        except Exception as e:
            print(f"Warning: Error creating indexes (they might already exist): {e}")
        
        print("Database setup completed")
        return collection
        
    except Exception as e:
        print(f"Error setting up database: {e}")
        print("Make sure MongoDB is running: 'mongod' or start MongoDB service")
        return None

def generate_text_embedding(text):
    """Generate text embedding using SentenceTransformer"""
    embedding = sentence_model.encode([text])[0]
    # Normalize for cosine similarity
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

def generate_image_embedding_from_path(image_path):
    """Generate image embedding from local file path"""
    if not USE_CLIP:
        # Fallback to random embedding if CLIP not available
        return np.random.random(512).astype('float32')
    
    try:
        # Open and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = clip_preprocess(image).unsqueeze(0).to(device)
        
        # Generate embedding
        with torch.no_grad():
            image_features = clip_model.encode_image(image_tensor)
            # Normalize the features
            image_features /= image_features.norm(dim=-1, keepdim=True)
            return image_features.cpu().numpy()[0]
            
    except Exception as e:
        print(f"Warning: Could not process image {image_path}: {e}")
        # Return random embedding as fallback
        return np.random.random(512).astype('float32')

def image_to_base64(image_path):
    """Convert image to base64 string for HTML display"""
    try:
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
            return f"data:image/jpeg;base64,{encoded_string}"
    except Exception as e:
        print(f"Error converting image to base64: {e}")
        return ""

def add_sample_products(collection):
    """Add sample products to the database using local images"""
    
    # Define the path to your images directory
    images_dir = os.path.join("images")
    
    # Create the directory if it doesn't exist
    os.makedirs(images_dir, exist_ok=True)
    
    # Sample products with their details
    products = [
        {
            "name": "Elegant Gold Chain Necklace",
            "category": "Necklaces",
            "description": "Beautiful 18k gold chain necklace with delicate links, perfect for everyday wear or special occasions",
            "price": 299.99,
            "image_file": "Elegant Gold Chain Necklace.jpg",
            "availability": True,
            "tags": ["gold", "chain", "elegant", "18k"]
        },
        {
            "name": "Diamond Solitaire Ring",
            "category": "Rings",
            "description": "Stunning 1-carat diamond solitaire ring set in platinum, perfect engagement ring",
            "price": 2499.99,
            "image_file": "Diamond Solitaire Ring.jpg",
            "availability": True,
            "tags": ["diamond", "solitaire", "platinum", "engagement"]
        },
        {
            "name": "Silver Drop Earrings",
            "category": "Earrings",
            "description": "Sterling silver drop earrings with cubic zirconia accents, lightweight and comfortable",
            "price": 89.99,
            "image_file": "Silver Drop Earrings.jpg",
            "availability": True,
            "tags": ["silver", "drop", "cubic zirconia", "sterling"]
        },
        {
            "name": "Pearl Tennis Bracelet",
            "category": "Bracelets",
            "description": "Classic freshwater pearl tennis bracelet with sterling silver clasp",
            "price": 199.99,
            "image_file": "Pearl Tennis Bracelet.jpg",
            "availability": False,
            "tags": ["pearl", "tennis", "freshwater", "classic"]
        },
        {
            "name": "Rose Gold Pendant Necklace",
            "category": "Necklaces",
            "description": "Delicate rose gold pendant necklace with heart-shaped charm",
            "price": 159.99,
            "image_file": "Rose Gold Pendant Necklace.jpg",
            "availability": True,
            "tags": ["rose gold", "pendant", "heart", "delicate"]
        },
        {
            "name": "Sapphire Stud Earrings",
            "category": "Earrings",
            "description": "Blue sapphire stud earrings set in 14k white gold with diamond halos",
            "price": 699.99,
            "image_file": "Sapphire Stud Earrings.jpg",
            "availability": True,
            "tags": ["sapphire", "stud", "white gold", "diamond halo"]
        }
    ]
    
    # Clear existing products
    collection.delete_many({})
    print("Cleared existing products")
    
    # Initialize FAISS indexes
    text_index = faiss.IndexFlatIP(384)  # all-MiniLM-L6-v2 dimension
    image_index = faiss.IndexFlatIP(512)  # CLIP dimension
    product_ids = []
    
    # Insert sample products
    for product in products:
        image_file = product['image_file']
        image_path = os.path.join(images_dir, image_file)
        
        # Set image_url with proper path
        product['image_url'] = f"images/{image_file}"
        
        # Generate embeddings if image exists
        if os.path.exists(image_path):
            # Generate text embedding
            text_data = f"{product['name']} {product['description']} {product['category']} {' '.join(product['tags'])}"
            text_embedding = generate_text_embedding(text_data)
            product['text_embedding'] = text_embedding.tolist()
            
            # Generate image embedding
            image_embedding = generate_image_embedding_from_path(image_path)
            product['image_embedding'] = image_embedding.tolist()
            
            # Add embeddings to FAISS indexes
            text_index.add(np.array([text_embedding]).astype('float32'))
            image_index.add(np.array([image_embedding]).astype('float32'))
            
            # Insert product into database
            result = collection.insert_one(product)
            product_ids.append(str(result.inserted_id))
            print(f"Added product: {product['name']}")
        else:
            print(f"Warning: Image not found for {product['name']}: {image_path}")
    
    print(f"\nAdded {len(product_ids)} products to the database")
    
    # Save indexes
    print("\nBuilding FAISS indexes...")
    faiss.write_index(text_index, "text_index.faiss")
    faiss.write_index(image_index, "image_index.faiss")
    with open("product_ids.pkl", "wb") as f:
        pickle.dump(product_ids, f)
    
    print("FAISS indexes created and saved")
    print(f"   - Text index: {text_index.ntotal, text_index.d}")
    print(f"   - Image index: {image_index.ntotal, image_index.d}")
    print(f"   - Product IDs: {len(product_ids)}")
    
    # Test search functionality
    print("\nTesting search functionality...")
    print("Indexes loaded for testing")
    
    # Test text search
    query = "gold necklace"
    query_embedding = generate_text_embedding(query)
    scores, indices = text_index.search(np.array([query_embedding]).astype('float32'), 3)
    
    print(f"\nText search results for '{query}':")
    for score, idx in zip(scores[0], indices[0]):
        if idx < len(product_ids):
            product = collection.find_one({"_id": ObjectId(product_ids[idx])})
            if product:
                print(f"   - {product['name']} (Score: {score:.3f}) - ${product['price']}")
    
    # Test image search
    if product_ids:
        sample_product = collection.find_one({"_id": ObjectId(product_ids[0])})
        if sample_product and 'image_embedding' in sample_product:
            sample_embedding = np.array(sample_product['image_embedding'])
            scores, indices = image_index.search(np.array([sample_embedding]).astype('float32'), 3)
            
            print("\nImage search results (sample):")
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(product_ids):
                    product = collection.find_one({"_id": ObjectId(product_ids[idx])})
                    if product:
                        print(f"   - {product['name']} (Score: {score:.3f}) - ${product['price']}")
    
    print("\n==================================================\nDatabase setup completed successfully!")
    print("\nNext steps:")
    print("1. Place your 6 jewelry images in the 'images' folder")
    print("2. Name them jewelry_1.jpg, jewelry_2.jpg, ..., jewelry_6.jpg")
    print("3. Run the FastAPI server: uvicorn server:app --reload --port 8000")
    print("4. Open the HTML chatbot in your browser")

if __name__ == "__main__":
    print("Starting E-commerce Chatbot Database Setup...")
    print("==================================================\n")
    
    # Setup database
    collection = setup_database()
    if collection is not None:
        add_sample_products(collection)