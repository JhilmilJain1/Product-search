from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from pydantic import BaseModel
import numpy as np
import faiss
import pickle
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import torch
from PIL import Image
import io
import base64
from pymongo import MongoClient
from bson import ObjectId
import json
import os
import shutil
from pathlib import Path
import uuid
from typing import List, Dict, Optional
import logging
from datetime import datetime
from clip import clip
from clip.model import convert_weights

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="E-commerce AI Chatbot", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "ecommerce_chatbot"
COLLECTION_NAME = "products"
UPLOAD_FOLDER = "static/images/uploaded"
PRODUCT_IMAGE_FOLDER = "static/images/products"
GEMINI_API_KEY = "your_gemini_api_key_here"

# Create necessary directories
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PRODUCT_IMAGE_FOLDER, exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Configure templates
templates = Jinja2Templates(directory="templates")

# Initialize AI models
print("Loading AI models...")
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load CLIP model
try:
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
    clip_model.eval()
    convert_weights(clip_model)
    USE_CLIP = True
except Exception as e:
    print(f"Warning: Could not load CLIP model: {e}")
    USE_CLIP = False

# Database connection
try:
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    products_collection = db[COLLECTION_NAME]
    print("✅ Connected to MongoDB")
except Exception as e:
    print(f"❌ Error connecting to MongoDB: {e}")
    products_collection = None

# Load FAISS indexes and product IDs
try:
    text_index = faiss.read_index("text_index.faiss")
    image_index = faiss.read_index("image_index.faiss")
    with open("product_ids.pkl", "rb") as f:
        product_ids = pickle.load(f)
    print(f"✅ Loaded FAISS indexes with {len(product_ids)} products")
except Exception as e:
    print(f"❌ Error loading FAISS indexes: {e}")
    text_index = None
    image_index = None
    product_ids = []

# Pydantic models
class ChatRequest(BaseModel):
    message: str
    
class ChatResponse(BaseModel):
    response: str
    products: List[Dict] = []
    
class Product(BaseModel):
    name: str
    category: str
    description: str
    price: float
    image_url: str
    availability: bool = True

class EcommerceBot:
    def __init__(self):
        self.store_info = {
            "location": "123 Fashion Street, New York, NY 10001",
            "return_policy": "30-day return policy for unworn items with tags",
            "shipping": "Free shipping on orders over $50",
            "contact": "support@fashionstore.com or 1-800-FASHION",
            "hours": "Mon-Sat: 9AM-9PM, Sun: 11AM-7PM"
        }
        self.load_indexes()
    
    def load_indexes(self):
        """Load FAISS indexes if they exist"""
        global text_index, image_index, product_ids
        try:
            if os.path.exists("text_index.faiss"):
                text_index = faiss.read_index("text_index.faiss")
                logger.info("Text index loaded successfully")
            else:
                # Initialize empty index with correct dimension
                text_index = faiss.IndexFlatIP(384)  # all-MiniLM-L6-v2 dimension
            
            if os.path.exists("image_index.faiss"):
                image_index = faiss.read_index("image_index.faiss")
                logger.info("Image index loaded successfully")
            else:
                # Initialize empty index with correct dimension
                image_index = faiss.IndexFlatIP(512)  # CLIP ViT-B/32 dimension
            
            if os.path.exists("product_ids.pkl"):
                with open("product_ids.pkl", "rb") as f:
                    product_ids = pickle.load(f)
                logger.info(f"Product IDs loaded: {len(product_ids)} products")
            else:
                product_ids = []
                
        except Exception as e:
            logger.error(f"Error loading indexes: {e}")
            # Initialize empty indexes
            text_index = faiss.IndexFlatIP(384)
            image_index = faiss.IndexFlatIP(512)
            product_ids = []
    
    def save_indexes(self):
        """Save FAISS indexes"""
        try:
            if text_index is not None:
                faiss.write_index(text_index, "text_index.faiss")
            if image_index is not None:
                faiss.write_index(image_index, "image_index.faiss")
            with open("product_ids.pkl", "wb") as f:
                pickle.dump(product_ids, f)
            logger.info("Indexes saved successfully")
        except Exception as e:
            logger.error(f"Error saving indexes: {e}")
    
    def generate_text_embedding(self, text: str) -> np.ndarray:
        """Generate text embedding using SentenceTransformer"""
        embedding = sentence_model.encode([text])[0]
        # Normalize for cosine similarity
        embedding = embedding / np.linalg.norm(embedding)
        return embedding
    
    def generate_image_embedding(self, image: Image.Image) -> np.ndarray:
        """Generate image embedding using CLIP or fallback"""
        if clip_model is None or clip_preprocess is None:
            # Fallback to random embedding if CLIP not available
            return np.random.random(512).astype('float32')
        
        try:
            image_tensor = clip_preprocess(image).unsqueeze(0).to(device)
            with torch.no_grad():
                image_features = clip_model.encode_image(image_tensor)
                # Normalize the features
                image_features /= image_features.norm(dim=-1, keepdim=True)
                return image_features.cpu().numpy()[0]
        except Exception as e:
            logger.error(f"Error generating image embedding: {e}")
            return np.zeros(512)  # Return zero vector as fallback
    
    def add_product_to_index(self, product_data: Dict):
        """Add product to FAISS indexes"""
        global text_index, image_index, product_ids
        
        try:
            # Generate text embedding
            text_to_embed = f"{product_data['name']} {product_data['category']} {product_data['description']}"
            text_embedding = self.generate_text_embedding(text_to_embed)
            
            # Initialize text index if needed
            if text_index is None:
                text_index = faiss.IndexFlatIP(text_embedding.shape[0])
            
            text_index.add(np.array([text_embedding]).astype('float32'))
            
            # Generate image embedding from image_url if available
            if 'image_url' in product_data and product_data['image_url']:
                try:
                    # Check if it's a local file path
                    if os.path.exists(product_data['image_url']):
                        image = Image.open(product_data['image_url']).convert('RGB')
                    # Or if it's in the images folder
                    elif os.path.exists(os.path.join('images', os.path.basename(product_data['image_url']))):
                        image = Image.open(os.path.join('images', os.path.basename(product_data['image_url']))).convert('RGB')
                    else:
                        # Try to find the image in common locations
                        possible_paths = [
                            product_data['image_url'],
                            os.path.join('static', 'images', 'products', os.path.basename(product_data['image_url'])),
                            os.path.join('images', os.path.basename(product_data['image_url']))
                        ]
                        
                        for path in possible_paths:
                            if os.path.exists(path):
                                image = Image.open(path).convert('RGB')
                                break
                        else:
                            logger.warning(f"Could not find image at {product_data['image_url']}")
                            image = None
                    
                    if image is not None:
                        image_embedding = self.generate_image_embedding(image)
                        
                        if image_index is None:
                            image_index = faiss.IndexFlatIP(image_embedding.shape[0])
                        
                        image_index.add(np.array([image_embedding]).astype('float32'))
                        logger.info(f"Added image embedding for {product_data['name']}")
                except Exception as img_error:
                    logger.error(f"Error processing image for {product_data['name']}: {img_error}")
            elif 'image_embedding' in product_data:
                image_embedding = np.array(product_data['image_embedding']).astype('float32')
                if image_index is None:
                    image_index = faiss.IndexFlatIP(image_embedding.shape[0])
                image_index.add(np.array([image_embedding]))
            
            product_ids.append(str(product_data['_id']))
            self.save_indexes()
            
        except Exception as e:
            logger.error(f"Error adding product to index: {e}")
    
    def search_products_by_text(self, query: str, k: int = 5) -> List[Dict]:
        """Search products using text similarity"""
        if text_index is None or len(product_ids) == 0:
            return []
        
        try:
            query_embedding = self.generate_text_embedding(query)
            scores, indices = text_index.search(
                np.array([query_embedding]).astype('float32'), k
            )
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(product_ids):
                    product_id = product_ids[idx]
                    if products_collection is not None:
                        product = products_collection.find_one({"_id": ObjectId(product_id)})
                        if product:
                            product['_id'] = str(product['_id'])
                            product['similarity_score'] = float(score)
                            results.append(product)
            
            return results
        except Exception as e:
            logger.error(f"Error searching products by text: {e}")
            return []
    
    def search_products_by_image(self, image: Image.Image, k: int = 5) -> List[Dict]:
        """Search products using image similarity"""
        if image_index is None or len(product_ids) == 0:
            return []
        
        try:
            image_embedding = self.generate_image_embedding(image)
            scores, indices = image_index.search(
                np.array([image_embedding]).astype('float32'), k
            )
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(product_ids):
                    product_id = product_ids[idx]
                    if products_collection is not None:
                        product = products_collection.find_one({"_id": ObjectId(product_id)})
                        if product:
                            product['_id'] = str(product['_id'])
                            product['similarity_score'] = float(score)
                            results.append(product)
            
            return results
        except Exception as e:
            logger.error(f"Error searching products by image: {e}")
            return []
    
    def handle_general_query(self, message: str) -> str:
        """Handle general chatbot queries using Gemini"""
        # Check for store-specific queries
        message_lower = message.lower()
        
        if any(word in message_lower for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']):
            return "Hello! Welcome to our fashion store! I can help you find products, answer questions about our store, or assist with any shopping needs. How can I help you today?"
        
        if 'location' in message_lower or 'address' in message_lower:
            return f"We're located at: {self.store_info['location']}"
        
        if 'return' in message_lower and 'policy' in message_lower:
            return f"Our return policy: {self.store_info['return_policy']}"
        
        if 'shipping' in message_lower:
            return f"Shipping info: {self.store_info['shipping']}"
        
        if 'contact' in message_lower or 'phone' in message_lower or 'email' in message_lower:
            return f"Contact us: {self.store_info['contact']}"
        
        if 'hours' in message_lower or 'open' in message_lower:
            return f"Store hours: {self.store_info['hours']}"
        
        # Use Gemini for general queries
        try:
            model = genai.GenerativeModel('gemini-pro')
            prompt = f"""You are a helpful customer service assistant for a fashion e-commerce store. 
            Respond to this customer query in a friendly, helpful manner: {message}
            
            Keep responses concise and relevant to fashion/shopping context."""
            
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            logger.error(f"Error with Gemini API: {e}")
            return "I'm sorry, I'm having trouble processing your request right now. Please try again later."
    
    def process_chat_message(self, message: str) -> ChatResponse:
        """Process chat message and return appropriate response"""
        message_lower = message.lower()
        
        # Check if it's a product search query
        product_keywords = ['show', 'find', 'search', 'looking for', 'necklace', 'ring', 'earring', 
                          'bracelet', 'gold', 'silver', 'diamond', 'jewelry', 'product', 'similar']
        
        if any(keyword in message_lower for keyword in product_keywords):
            # Search for products
            products = self.search_products_by_text(message, k=6)
            
            if products:
                response = f"I found {len(products)} products matching your search:"
                return ChatResponse(response=response, products=products)
            else:
                response = "I couldn't find any products matching your search. Would you like to browse our featured items or try a different search term?"
                return ChatResponse(response=response, products=[])
        
        # Handle general queries
        response = self.handle_general_query(message)
        return ChatResponse(response=response, products=[])

# Initialize bot
bot = EcommerceBot()

@app.on_event("startup")
async def startup_event():
    """Initialize the application"""
    logger.info("Starting E-commerce AI Chatbot...")
    
    # Create necessary directories
    os.makedirs("data", exist_ok=True)
    
    # Create indexes if collection exists and has data
    try:
        if products_collection is not None and products_collection.count_documents({}) > 0:
            logger.info("Products found in database. Building indexes...")
    except Exception as e:
        logger.error(f"Error checking database: {e}")

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Serve the chatbot interface"""
    return templates.TemplateResponse("chatbot.html", {"request": request})

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle text-only chat messages"""
    try:
        response = bot.process_chat_message(request.message)
        return response
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/upload")
async def upload_image(file: UploadFile = File(...), query: str = ""):
    """Handle image upload with optional text query"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Save uploaded image for debugging (optional)
        os.makedirs("static/images/uploaded", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"uploaded_{timestamp}.jpg"
        image_path = f"static/images/uploaded/{filename}"
        image.save(image_path)
        
        # Check if we have any products in the database
        product_count = 0
        if products_collection is not None:
            product_count = products_collection.count_documents({})
        
        # Log information about the search
        logger.info(f"Searching for similar products. Database has {product_count} products. FAISS index has {len(product_ids)} products.")
        
        # If we have no products, return a helpful message
        if product_count == 0 or len(product_ids) == 0:
            return {
                "response": "Our product database is currently empty. Please add some products first.",
                "products": [],
                "query": query
            }
        
        # Search for similar products with a lower threshold
        products = bot.search_products_by_image(image, k=5)
        
        # If we found products, return them
        if products:
            # Lower the similarity threshold to be more inclusive
            # Simplified response to avoid duplication in the frontend
            if products[0]['similarity_score'] > 0.7:  # Reduced from 0.9
                response = "Found an exact match"
            else:
                response = "Found similar products"
            
            # Log the found products
            logger.info(f"Found {len(products)} similar products. Top similarity score: {products[0]['similarity_score']}")
            
            # Ensure each product has image_url field
            for product in products:
                if 'image_path' in product and not 'image_url' in product:
                    product['image_url'] = product['image_path']
                # Check if image_url is a filename that exists in the images folder
                if 'image_url' in product and not product['image_url'].startswith(('http', 'static/', 'images/')):
                    image_filename = product['image_url']
                    if os.path.exists(os.path.join('images', image_filename)):
                        product['image_url'] = f'images/{image_filename}'
            
            return {
                "response": response,
                "products": products,
                "query": query,
                "image_path": f"static/images/uploaded/{filename}"
            }
        else:
            # If no products found, try to rebuild the index
            logger.warning("No products found. Attempting to rebuild image index...")
            
            # Get all products from database
            if products_collection is not None:
                all_products = list(products_collection.find({}))
                
                # If we have products but no matches, rebuild the index
                if all_products:
                    for product in all_products:
                        product['_id'] = str(product['_id'])
                        bot.add_product_to_index(product)
                    
                    # Try search again after rebuilding
                    products = bot.search_products_by_image(image, k=5)
                    
                    if products:
                        logger.info(f"Found {len(products)} products after rebuilding index")
                        
                        # Ensure each product has image_url field
                        for product in products:
                            if 'image_path' in product and not 'image_url' in product:
                                product['image_url'] = product['image_path']
                            # Check if image_url is a filename that exists in the images folder
                            if 'image_url' in product and not product['image_url'].startswith(('http', 'static/', 'images/')):
                                image_filename = product['image_url']
                                if os.path.exists(os.path.join('images', image_filename)):
                                    product['image_url'] = f'images/{image_filename}'
                        
                        return {
                            "response": "After updating our catalog, I found these similar products:",
                            "products": products,
                            "query": query,
                            "image_path": f"static/images/uploaded/{filename}"
                        }
            
            # If still no products, return a helpful message
            return {
                "response": "I couldn't find similar products for this image. Would you like to browse our featured items?",
                "products": [],
                "query": query,
                "image_path": f"static/images/uploaded/{filename}"
            }
            
    except Exception as e:
        logger.error(f"Error in upload endpoint: {e}")
        raise HTTPException(status_code=500, detail="Error processing image")

@app.post("/add_product")
async def add_product(product: Product):
    """Add a new product to the database and indexes"""
    try:
        if products_collection is None:
            raise HTTPException(status_code=500, detail="Database not available")
            
        # Insert product into MongoDB
        product_data = product.dict()
        product_data['created_at'] = datetime.now()
        
        result = products_collection.insert_one(product_data)
        product_data['_id'] = result.inserted_id
        
        # Add to FAISS indexes
        bot.add_product_to_index(product_data)
        
        return {
            "message": "Product added successfully",
            "product_id": str(result.inserted_id)
        }
    except Exception as e:
        logger.error(f"Error adding product: {e}")
        raise HTTPException(status_code=500, detail="Error adding product")

@app.get("/products")
async def get_products(limit: int = 20):
    """Get all products from database"""
    try:
        if products_collection is None:
            return {"products": []}
            
        products = list(products_collection.find({}).limit(limit))
        for product in products:
            product['_id'] = str(product['_id'])
        return {"products": products}
    except Exception as e:
        logger.error(f"Error getting products: {e}")
        raise HTTPException(status_code=500, detail="Error retrieving products")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "indexes_loaded": {
            "text_index": text_index is not None,
            "image_index": image_index is not None,
            "products_count": len(product_ids)
        }
    }

@app.delete("/reset_indexes")
async def reset_indexes():
    """Reset FAISS indexes (for development/testing)"""
    global text_index, image_index, product_ids
    
    try:
        text_index = None
        image_index = None
        product_ids = []
        
        # Remove index files
        for file in ["text_index.faiss", "image_index.faiss", "product_ids.pkl"]:
            if os.path.exists(file):
                os.remove(file)
        
        return {"message": "Indexes reset successfully"}
    except Exception as e:
        logger.error(f"Error resetting indexes: {e}")
        raise HTTPException(status_code=500, detail="Error resetting indexes")

@app.post("/rebuild_indexes")
async def rebuild_indexes():
    """Rebuild FAISS indexes from database products"""
    global text_index, image_index, product_ids
    
    try:
        # Reset indexes
        text_index = faiss.IndexFlatIP(384)  # all-MiniLM-L6-v2 dimension
        image_index = faiss.IndexFlatIP(512)  # CLIP ViT-B/32 dimension
        product_ids = []
        
        # Get all products from database
        if products_collection is None:
            raise HTTPException(status_code=500, detail="Database not available")
            
        all_products = list(products_collection.find({}))
        logger.info(f"Found {len(all_products)} products in database. Rebuilding indexes...")
        
        # Add each product to the index
        for product in all_products:
            product['_id'] = str(product['_id'])
            bot.add_product_to_index(product)
        
        # Save indexes
        bot.save_indexes()
        
        return {
            "message": f"Indexes rebuilt successfully with {len(product_ids)} products",
            "products_indexed": len(product_ids)
        }
    except Exception as e:
        logger.error(f"Error rebuilding indexes: {e}")
        raise HTTPException(status_code=500, detail="Error rebuilding indexes")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)