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
import re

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

# Mount static files directory
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve product images from the root /images path
app.mount("/images", StaticFiles(directory="images"), name="product_images")

# Templates
templates = Jinja2Templates(directory="templates")

# Configuration
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "ecommerce_chatbot"
COLLECTION_NAME = "products"
UPLOAD_FOLDER = "static/images/uploaded"
PRODUCT_IMAGE_FOLDER = "images"  # Changed from "static/images/products"
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "your_gemini_api_key_here")

# Configure Gemini API if key is available
if GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here":
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        logger.info("✅ Gemini API configured successfully")
    except Exception as e:
        logger.warning(f"⚠️ Could not configure Gemini API: {e}")
else:
    logger.info("ℹ️ Gemini API key not provided - using fallback responses")

# Create necessary directories
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PRODUCT_IMAGE_FOLDER, exist_ok=True)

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
        self.last_detected_category = None  # Track the last detected category from image upload
        self.last_shown_products = []  # Track the last shown products for context
        
        # Define stronger category indicators for each jewelry type with weights
        self.category_indicators = {
            'bracelet': {
                'terms': ['bracelet', 'bangle', 'cuff', 'wristband', 'wristlet', 'charm bracelet', 'wrist jewelry', 'armlet'],
                'weight': 2.0,  # Higher weight for bracelet indicators
                'negative_terms': ['neck', 'pendant', 'choker', 'lariat']  # Terms that indicate NOT a bracelet
            },
            'necklace': {
                'terms': ['necklace', 'pendant', 'choker', 'lariat', 'collar', 'torc', 'neck chain'],
                'weight': 1.5,
                'negative_terms': ['wrist', 'bangle', 'cuff']
            },
            'ring': {
                'terms': ['ring', 'band', 'wedding', 'engagement', 'solitaire', 'eternity', 'finger ring'],
                'weight': 1.5,
                'negative_terms': []
            },
            'earring': {
                'terms': ['earring', 'stud', 'hoop', 'dangle', 'huggie', 'ear cuff', 'ear jewelry', 'drop earring', 'chandelier', 'ear', 'earlobe'],
                'weight': 2.5,  # Increased weight for earring terms
                'negative_terms': ['necklace', 'bracelet', 'ring', 'band']
            }
        }
        
        self.load_indexes()
    
    def extract_category_from_text(self, text: str) -> Optional[str]:
        """Extract jewelry category from text input"""
        text_lower = text.lower().strip()
        
        # Log input text
        logger.info(f"Extracting category from text: {text_lower}")
        
        # Handle plurals by removing 's' if present
        search_text = text_lower
        if search_text.endswith('s'):
            search_text = search_text[:-1]
            logger.info(f"Stripped plural 's', search text: {search_text}")
        
        max_score = 0
        best_category = None
        category_scores = {}
        
        for category, cat_data in self.category_indicators.items():
            score = 0
            matched_terms = []
            
            # Check positive terms
            for variation in cat_data['terms']:
                var_base = variation.strip('s')  # Handle both singular and plural forms
                if var_base in search_text or var_base in text_lower:
                    score += cat_data['weight']
                    matched_terms.append(variation)
            
            # Check negative terms
            for neg_term in cat_data['negative_terms']:
                if neg_term in text_lower:
                    score -= cat_data['weight']
                    matched_terms.append(f"negative: {neg_term}")
            
            category_scores[category] = {
                'score': score,
                'matched_terms': matched_terms
            }
            
            if score > max_score:
                max_score = score
                best_category = category
        
        # Log category detection results
        logger.info("Category detection results:")
        for category, result in category_scores.items():
            logger.info(f"{category}: score={result['score']}, matches={result['matched_terms']}")
        logger.info(f"Selected category: {best_category} with score {max_score}")
        
        return best_category
    
    def understand_context_intent(self, message: str) -> dict:
        """Use LLM-based understanding to determine if user is asking about previously shown products"""
        if not self.last_shown_products:
            return None
            
        # Create a prompt for understanding context without keywords
        product_names = [p['name'] for p in self.last_shown_products]
        
        # Use semantic understanding instead of keyword matching
        message_lower = message.lower().strip()
        
        # Simple semantic understanding approach
        # This simulates LLM understanding by analyzing intent rather than keywords
        
        # Check if the message is asking about the context (products just shown)
        context_signals = {
            'price': [
                "how much", "price", "cost", "expensive", "cheap", "what's the price",
                "tell me its", "tell me the", "how much is", "what does it cost"
            ],
            'info': [
                "tell me about", "what is", "what are", "describe", "tell me more",
                "more info", "more information", "details", "explain", "what's this",
                "what's that", "tell me", "show me more"
            ]
        }
        
        # Check for context-dependent messages (short, referring to previous)
        is_short_message = len(message_lower.split()) <= 5
        has_reference_words = any(word in message_lower for word in ["it", "this", "that", "these", "those", "them"])
        
        # Determine intent based on message characteristics
        intent_type = None
        confidence = 0.0
        
        # Check for price-related context
        for price_signal in context_signals['price']:
            if price_signal in message_lower:
                if is_short_message or has_reference_words:
                    intent_type = "price"
                    confidence = 0.85
                    break
        
        # Check for info-related context if not already determined
        if not intent_type:
            for info_signal in context_signals['info']:
                if info_signal in message_lower:
                    if is_short_message or has_reference_words:
                        intent_type = "info"
                        confidence = 0.85
                        break
        
        # Handle very short ambiguous messages
        if not intent_type and is_short_message and has_reference_words:
            # Messages like "tell me" or "what's this" likely refer to context
            intent_type = "info"
            confidence = 0.7
        
        if intent_type and confidence > 0.6:
            return {"type": intent_type, "confidence": confidence}
        
        return None
    
    def understand_price_intent(self, message: str) -> bool:
        """Use semantic understanding to determine if user is asking about price"""
        message_lower = message.lower().strip()
        
        # Semantic price indicators - more flexible than keywords
        price_indicators = [
            "how much", "price", "cost", "expensive", "cheap", "affordable",
            "what's the price", "what does it cost", "how much does", "price of",
            "tell me the price", "give me the price", "what's the cost",
            "how expensive", "how cheap"
        ]
        
        # Check if any price indicator is present
        for indicator in price_indicators:
            if indicator in message_lower:
                return True
        
        # Additional check for price-related context when no products shown yet
        price_words = ["price", "cost", "expensive", "cheap", "affordable"]
        return any(word in message_lower for word in price_words)
    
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
        if not USE_CLIP:
            # Fallback to random embedding if CLIP not available
            return np.random.random(512).astype('float32')
        
        try:
            # Preprocess image
            image_tensor = clip_preprocess(image).unsqueeze(0).to(device)
            
            # Generate embedding
            with torch.no_grad():
                image_features = clip_model.encode_image(image_tensor)
                # Normalize the features
                image_features /= image_features.norm(dim=-1, keepdim=True)
                return image_features.cpu().numpy()[0]
                
        except Exception as e:
            logger.error(f"Error generating image embedding: {e}")
            return np.random.random(512).astype('float32')
    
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
    
    def search_products_by_text(self, query: str, k: int = 5, category_filter: str = None) -> List[Dict]:
        """Search products using text similarity with optional category filter"""
        if text_index is None or len(product_ids) == 0:
            return []
        
        def normalize_category(cat: str) -> str:
            """Normalize category name for comparison"""
            if not cat:
                return ""
            cat = cat.lower().strip()
            if cat.endswith('s') and len(cat) > 1:
                cat = cat[:-1]
            return cat
        
        try:
            # First, detect category from query if no filter provided
            if not category_filter:
                category_filter = self.extract_category_from_text(query)
            
            # Normalize the category filter if provided
            normalized_category_filter = normalize_category(category_filter) if category_filter else None
            
            # Log category detection results
            logger.info(f"Query: {query}")
            logger.info(f"Detected category filter: {category_filter}")
            logger.info(f"Normalized category filter: {normalized_category_filter}")
            
            # Generate embedding for the search query
            query_embedding = self.generate_text_embedding(query)
            
            # Search for more items initially to ensure we find category matches
            search_k = k * 3 if normalized_category_filter else k
            scores, indices = text_index.search(
                np.array([query_embedding]).astype('float32'), min(search_k, len(product_ids))
            )
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(product_ids):
                    product_id = product_ids[idx]
                    if products_collection is not None:
                        product = products_collection.find_one({"_id": ObjectId(product_id)})
                        if product:
                            # Apply category filter if specified
                            if normalized_category_filter:
                                product_category = normalize_category(product.get('category', ''))
                                if product_category != normalized_category_filter:
                                    continue
                            
                            # Ensure consistent image field naming with proper path
                            if 'image_file' in product and 'image_url' not in product:
                                product['image_url'] = f"images/{product['image_file']}"
                            
                            product['_id'] = str(product['_id'])
                            product['similarity_score'] = float(score)
                            results.append(product)
                            
                            # Stop if we've found enough results
                            if len(results) >= k:
                                break
            
            # Log search results for debugging
            logger.info(f"Search query: {query}, Category filter: {category_filter}, Found {len(results)} results")
            for product in results:
                logger.info(f"Found product: {product['name']} ({product['category']}) - Score: {product['similarity_score']}")
            
            return results
        except Exception as e:
            logger.error(f"Error searching products by text: {e}")
            return []
    
    def search_products_by_image(self, image: Image.Image, k: int = 5, category: str = None, auto_detect_category: bool = True) -> List[Dict]:
        """Search products using image similarity with optional category filter and auto-detection"""
        if image_index is None or len(product_ids) == 0:
            return []
        
        try:
            # Generate image embedding
            image_embedding = self.generate_image_embedding(image)
            
            # Search for more items initially to have better chance of finding matches
            initial_search_k = min(50, len(product_ids))  # Search up to 50 items
            scores, indices = image_index.search(
                np.array([image_embedding]).astype('float32'), initial_search_k
            )
            
            # Get initial results with similarity threshold
            initial_results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(product_ids):
                    product_id = product_ids[idx]
                    if products_collection is not None:
                        product = products_collection.find_one({"_id": ObjectId(product_id)})
                        if product:
                            product['_id'] = str(product['_id'])
                            product['similarity_score'] = float(score)
                            if 'category' in product:
                                product['category'] = product['category'].lower()
                            # Ensure consistent image field naming with proper path
                            if 'image_file' in product and 'image_url' not in product:
                                product['image_url'] = f"images/{product['image_file']}"
                            initial_results.append(product)
            
            # If no results above threshold, use top 3 matches regardless of score
            if not initial_results and len(indices[0]) > 0:
                for i in range(min(3, len(indices[0]))):
                    product_id = product_ids[indices[0][i]]
                    if products_collection is not None:
                        product = products_collection.find_one({"_id": ObjectId(product_id)})
                        if product:
                            product['_id'] = str(product['_id'])
                            product['similarity_score'] = float(scores[0][i])
                            if 'category' in product:
                                product['category'] = product['category'].lower()
                            # Ensure consistent image field naming with proper path
                            if 'image_file' in product and 'image_url' not in product:
                                product['image_url'] = f"images/{product['image_file']}"
                            initial_results.append(product)
            
            # Auto-detect category based on visual similarity
            if category is None and auto_detect_category and initial_results:
                # Group by category and calculate average similarity
                category_scores = {}
                for result in initial_results:
                    cat = result.get('category', '').lower()
                    if not cat:
                        continue
                    if cat not in category_scores:
                        category_scores[cat] = {'sum': 0.0, 'count': 0}
                    category_scores[cat]['sum'] += result['similarity_score']
                    category_scores[cat]['count'] += 1
                
                # Calculate average score per category
                avg_scores = {}
                for cat, data in category_scores.items():
                    avg_scores[cat] = data['sum'] / data['count']
                
                # Sort categories by average score
                sorted_categories = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)
                logger.info(f"Category average scores: {sorted_categories}")
                
                if sorted_categories:
                    # Use the category with highest average similarity
                    category = sorted_categories[0][0]
                    logger.info(f"Auto-detected category from image: {category} with avg score {sorted_categories[0][1]:.4f}")
            
            # Filter results by category if specified
            results = []
            for result in initial_results:
                if category:
                    product_category = result.get('category', '').lower()
                    if product_category != category:
                        continue
                results.append(result)
                if len(results) >= k:
                    break
            
            return results
            
        except Exception as e:
            logger.error(f"Error in search_products_by_image: {e}")
            logger.exception("Full traceback:")
            return []
    
    def handle_price_query(self, message: str) -> str:
        """Handle price-related queries by searching products with category filtering"""
        message_lower = message.lower()
        
        # Extract potential product name or search terms
        price_keywords = ['price', 'cost', 'how much', 'expensive', 'cheap', 'affordable']
        
        # Extract category from the message
        detected_category = self.extract_category_from_text(message_lower)
        
        # Remove price keywords to get the product search terms
        search_terms = message_lower
        for keyword in price_keywords:
            search_terms = search_terms.replace(keyword, '').strip()
        
        # Clean up common words
        common_words = ['of', 'the', 'this', 'that', 'is', 'are', 'what', 'whats', "what's", 'tell', 'me', 'a', 'an']
        for word in common_words:
            search_terms = ' '.join([t for t in search_terms.split() if t != word])
        
        if not search_terms.strip():
            if detected_category:
                search_terms = detected_category  # If only category is mentioned, search within that category
            else:
                return "Could you please specify which product or category you'd like to know the price for? For example, 'What's the price of gold necklaces?'"
        
        # Search for products based on the query with category filter
        products = self.search_products_by_text(search_terms, k=5, category_filter=detected_category)
        
        if products:
            if detected_category:
                # Filter products to only include those in the detected category
                filtered_products = [p for p in products 
                                  if detected_category in p.get('category', '').lower()]
                if not filtered_products and products:  # If no products in category but we have results
                    return f"I found products, but none in the {detected_category} category. Would you like to see similar products?"
                products = filtered_products or products  # Fall back to all products if none in category
            
            if len(products) == 1:
                product = products[0]
                return f"The price of the {product['name']} is ${product['price']:.2f}."
            else:
                # Group products by category if no specific category was mentioned
                if not detected_category and len(set(p['category'].lower() for p in products)) > 1:
                    response = f"I found several products. Here are their prices by category:\n"
                    categories = {}
                    for product in products:
                        cat = product['category'].lower()
                        if cat not in categories:
                            categories[cat] = []
                        categories[cat].append(product)
                    
                    for cat, cat_products in categories.items():
                        response += f"\n{cat.title()}s:\n"
                        for product in cat_products:
                            response += f"- {product['name']}: ${product['price']:.2f}\n"
                    return response
                else:
                    # Multiple products found in same category, show options
                    response = f"I found {len(products)} {detected_category}s. Here are their prices:\n" if detected_category else "I found several products. Here are their prices:\n"
                    for i, product in enumerate(products, 1):
                        response += f"{i}. {product['name']} - ${product['price']:.2f}\n"
                    return response
        else:
            if detected_category:
                return f"I couldn't find any {detected_category}s matching your search. Would you like to browse other {detected_category}s or try a different search term?"
            return f"I couldn't find any products matching '{search_terms}'. Could you please be more specific or browse our products to see prices?"

    def handle_category_query(self, message: str) -> str:
        """Handle queries about available jewelry categories using LLM understanding"""
        
        # Use LLM to understand if this is a category query
        category_understanding_prompt = f"""
        Determine if this user message is asking about available jewelry categories, types, or products.
        
        User message: "{message}"
        
        Consider these as category queries:
        - Asking what jewelry/categories/types are available
        - Wanting to know what's in the collection
        - Inquiring about product range or assortment
        - Questions about what can be bought/shopped
        - Asking for specific categories (e.g., "do you have watches?")
        
        Respond with only "YES" if it's a category query, or "NO" if it's not.
        """
        
        try:
            import google.generativeai as genai
            genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
            model = genai.GenerativeModel('gemini-pro')
            
            response = model.generate_content(category_understanding_prompt)
            is_category_query = response.text.strip().upper() == "YES"
            
        except Exception as e:
            # Fallback to simple keyword detection if LLM fails
            print(f"LLM category detection failed: {e}")
            message_lower = message.lower()
            is_category_query = any(word in message_lower for word in ['category', 'type', 'jewelry', 'jewellery', 'what', 'available', 'sell', 'have'])
        
        if is_category_query:
            # Get all unique categories from the database
            if products_collection is not None:
                try:
                    categories = products_collection.distinct("category")
                    if categories:
                        # Clean and normalize categories
                        clean_categories = [cat.strip() for cat in categories if cat and cat.strip()]
                        if clean_categories:
                            # Use a set to ensure unique categories and standardize names
                            available_categories = set()
                            
                            for cat in clean_categories:
                                cat_lower = cat.lower()
                                if 'necklace' in cat_lower or 'pendant' in cat_lower:
                                    available_categories.add('Necklaces')
                                elif 'ring' in cat_lower and 'earring' not in cat_lower:  # Avoid "earring" matching "ring"
                                    available_categories.add('Rings')
                                elif 'earring' in cat_lower:
                                    available_categories.add('Earrings')
                                elif 'bracelet' in cat_lower or 'bangle' in cat_lower or 'cuff' in cat_lower:
                                    available_categories.add('Bracelets')
                                else:
                                    available_categories.add(cat)
                            
                            # Check if user is asking about a specific category
                            message_lower = message.lower()
                            requested_categories = []
                            
                            for available_cat in available_categories:
                                cat_lower = available_cat.lower()
                                if cat_lower in message_lower or cat_lower[:-1] in message_lower:  # Check singular/plural
                                    requested_categories.append(available_cat)
                            
                            # If user asked for specific categories that don't exist
                            if requested_categories:
                                # Check which requested categories are actually available
                                missing_categories = []
                                for requested in requested_categories:
                                    if requested not in available_categories:
                                        missing_categories.append(requested)
                                
                                if missing_categories:
                                    return f"❌ Sorry, we don't currently have {missing_categories[0]} in our collection. Our available categories are: {', '.join(sorted(available_categories))}."
                            
                            # Build response with available categories
                            response = "💎 We have a beautiful collection of jewelry! Here are our available categories:\n\n"
                            
                            # Use consistent order and ensure all main types are included
                            main_order = ['Necklaces', 'Rings', 'Earrings', 'Bracelets']
                            for category_name in main_order:
                                if category_name in available_categories:
                                    response += f"• {category_name}\n"
                                    available_categories.discard(category_name)
                            
                            # Add any remaining unique categories
                            for remaining_cat in sorted(available_categories):
                                response += f"• {remaining_cat}\n"
                            
                            response += "\nYou can browse any of these categories by asking me to show you specific types, like 'show me necklaces' or 'find rings'."
                            return response
                    
                except Exception as e:
                    logger.error(f"Error fetching categories: {e}")
            
            # Fallback response with known categories
            return "💎 We specialize in beautiful jewelry! Our main categories include:\n\n• Necklaces\n• Rings\n• Earrings\n• Bracelets\n\nEach category has various styles and designs. You can ask me to show you specific types, like 'show me gold necklaces' or 'find diamond rings'. What interests you most?"
        
        return None

    def handle_general_query(self, message: str) -> str:
        """Handle general chatbot queries with fallback logic"""
        # Check for store-specific queries
        message_lower = message.lower()
        
        # Handle category queries first
        category_response = self.handle_category_query(message)
        if category_response:
            return category_response
        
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
        
        # Check for price-related queries
        if any(word in message_lower for word in ['price', 'cost', 'how much', 'expensive', 'cheap', 'affordable']):
            return self.handle_price_query(message)
        
        # Check for availability queries
        if any(word in message_lower for word in ['available', 'availability', 'in stock', 'stock']):
            return self.handle_availability_query(message)
        
        # Use Gemini for general queries only if API key is configured
        try:
            if GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here":
                genai.configure(api_key=GEMINI_API_KEY)
                model = genai.GenerativeModel('gemini-pro')
                prompt = f"""You are a helpful customer service assistant for a fashion e-commerce store. 
                Respond to this customer query in a friendly, helpful manner: {message}
                
                Keep responses concise and relevant to fashion/shopping context."""
                
                response = model.generate_content(prompt)
                return response.text
            else:
                # Fallback response when Gemini API is not configured
                return self.handle_fallback_response(message)
        except Exception as e:
            logger.error(f"Error with Gemini API: {e}")
            return self.handle_fallback_response(message)
    
    def handle_availability_query(self, message: str) -> str:
        """Handle availability-related queries"""
        message_lower = message.lower()
        
        # Extract product search terms
        availability_keywords = ['available', 'availability', 'in stock', 'stock']
        search_terms = message_lower
        for keyword in availability_keywords:
            search_terms = search_terms.replace(keyword, '').strip()
        
        # Clean up common words
        common_words = ['of', 'the', 'this', 'that', 'is', 'are', 'what', 'whats', "what's", 'tell', 'me']
        for word in common_words:
            search_terms = search_terms.replace(f' {word} ', ' ').strip()
        
        if not search_terms:
            return "Which product would you like to check availability for? Please specify the product name."
        
        # Search for products
        products = self.search_products_by_text(search_terms, k=3)
        
        if products:
            if len(products) == 1:
                product = products[0]
                availability = "in stock" if product.get('availability', True) else "out of stock"
                return f"The {product['name']} is currently {availability}."
            else:
                response = "Here's the availability for the products I found:\n"
                for i, product in enumerate(products, 1):
                    availability = "in stock" if product.get('availability', True) else "out of stock"
                    response += f"{i}. {product['name']} - {availability}\n"
                return response
        else:
            return f"I couldn't find any products matching '{search_terms}'. Could you please be more specific?"
    
    def handle_gift_suggestions(self, message: str) -> ChatResponse:
        """Handle gift suggestion queries by suggesting jewelry from database"""
        message_lower = message.lower()
        
        # Gift-related keywords
        gift_keywords = ['gift', 'present', 'suggest', 'recommend', 'friend', 'birthday', 'anniversary', 'special', 'occasion']
        
        # Check if this is a gift-related query
        is_gift_query = any(keyword in message_lower for keyword in gift_keywords)
        
        if is_gift_query:
            # Get available products for gifting
            available_products = []
            if products_collection is not None:
                available_products = list(products_collection.find({"availability": True}))
            
            if available_products:
                # Group products by category for better suggestions
                categories = {}
                for product in available_products:
                    category = product.get('category', 'Other')
                    if category not in categories:
                        categories[category] = []
                    categories[category].append(product)
                
                # Select top products from different categories for variety
                suggested_products = []
                for category, products in categories.items():
                    # Take top 2 from each category
                    suggested_products.extend(products[:2])
                    if len(suggested_products) >= 6:  # Limit to 6 suggestions
                        break
                
                # Prepare response
                response = "I'd love to help you find the perfect gift! Here are some beautiful jewelry pieces that would make wonderful gifts:"
                
                # Format suggestions by category
                response += "\n\n"
                for category, products in categories.items():
                    if products:
                        response += f"**{category}s:**\n"
                        for product in products[:2]:  # Show max 2 per category
                            response += f"- {product['name']} - ${product['price']:.2f}\n"
                        response += "\n"
                
                response += "Would you like to see more details about any of these pieces, or would you prefer suggestions for a specific type of jewelry?"
                
                # Convert ObjectId to string and add image URLs
                for product in suggested_products:
                    product['_id'] = str(product['_id'])
                    if 'image_file' in product and 'image_url' not in product:
                        product['image_url'] = f"images/{product['image_file']}"
                
                # Update last shown products for context
                self.last_shown_products = suggested_products
                return ChatResponse(response=response, products=suggested_products)
            else:
                return ChatResponse(response="I'm sorry, but we don't have any jewelry currently available for gifting. Please check back later or contact our store for special orders.", products=[])
        
        return None

    def handle_fallback_response(self, message: str) -> str:
        """Handle queries when Gemini API is not available"""
        message_lower = message.lower()
        
        # Common shopping-related responses
        if any(word in message_lower for word in ['help', 'assist', 'support']):
            return "I'm here to help! I can help you find products, check prices, availability, and provide store information. What would you like to know?"
        
        if any(word in message_lower for word in ['thank', 'thanks']):
            return "You're welcome! Is there anything else I can help you with today?"
        
        if any(word in message_lower for word in ['buy', 'purchase', 'order']):
            return "Great! To complete your purchase, please add the items you're interested in to your cart and proceed to checkout. If you need help finding specific products, just let me know!"
        
        if any(word in message_lower for word in ['recommend', 'suggest', 'best']):
            return "I'd be happy to help you find the perfect product! Could you tell me what type of jewelry you're looking for? For example, necklaces, rings, earrings, or bracelets?"
        
        # Default response
        return "I'm here to help with your shopping needs! I can help you find products, check prices and availability, or provide store information. What would you like to know?"
    
    def process_chat_message(self, message: str) -> ChatResponse:
        """Process chat message and return appropriate response with category filtering"""
        message_lower = message.lower()
        
        def normalize_category(cat: str) -> str:
            """Normalize category name for comparison"""
            if not cat:
                return ""
            # Convert to lowercase, remove any extra whitespace, and singularize
            cat = cat.lower().strip()
            if cat.endswith('s') and len(cat) > 1:
                cat = cat[:-1]
            return cat

        # Use LLM to understand if the user is asking about previously shown products
        context_intent = self.understand_context_intent(message)
        
        # Determine if this is a price query using semantic understanding
        is_price_query = self.understand_price_intent(message)
        
        # Handle context-sensitive queries based on LLM understanding
        if context_intent and self.last_shown_products:
            if context_intent['type'] == 'price':
                if len(self.last_shown_products) == 1:
                    product = self.last_shown_products[0]
                    response = f"The price of the {product['name']} is ${product['price']:.2f}."
                    return ChatResponse(response=response, products=[product])
                else:
                    response = "Here are the prices for the products I showed you:\n"
                    for i, product in enumerate(self.last_shown_products, 1):
                        response += f"{i}. {product['name']} - ${product['price']:.2f}\n"
                    return ChatResponse(response=response, products=self.last_shown_products)
            
            elif context_intent['type'] == 'info':
                if len(self.last_shown_products) == 1:
                    product = self.last_shown_products[0]
                    description = f"{product['name']} - a beautiful {product.get('category', 'jewelry piece')}"
                    if product.get('description'):
                        description += f". {product['description']}"
                    response = f"Here's more information about {product['name']}:\n{description}\nPrice: ${product['price']:.2f}"
                    return ChatResponse(response=response, products=[product])
                else:
                    response = "Here are the products I showed you:\n"
                    for i, product in enumerate(self.last_shown_products, 1):
                        response += f"{i}. {product['name']} - ${product['price']:.2f}\n"
                    return ChatResponse(response=response, products=self.last_shown_products)
        
        # Check for category queries before product search
        category_response = self.handle_category_query(message)
        if category_response:
            return ChatResponse(response=category_response, products=[])

        # Enhanced category detection for non-existent categories
        detected_category = self.extract_category_from_text(message)
        
        # Get available categories to check against
        available_categories = set()
        if products_collection is not None:
            try:
                categories = products_collection.distinct("category")
                for cat in categories:
                    cat_lower = cat.lower()
                    if 'necklace' in cat_lower or 'pendant' in cat_lower:
                        available_categories.add('Necklaces')
                    elif 'ring' in cat_lower and 'earring' not in cat_lower:
                        available_categories.add('Rings')
                    elif 'earring' in cat_lower:
                        available_categories.add('Earrings')
                    elif 'bracelet' in cat_lower or 'bangle' in cat_lower:
                        available_categories.add('Bracelets')
                    else:
                        available_categories.add(cat)
            except Exception as e:
                logger.error(f"Error checking categories: {e}")
                available_categories = {'Necklaces', 'Rings', 'Earrings', 'Bracelets'}
        
        # Check if user is asking about a specific category that doesn't exist
        # Look for category-related keywords in the message
        category_keywords = ['nose', 'nosepin', 'nose pin', 'nose ring', 'nose stud', 
                          'anklet', 'anklets', 'watch', 'watches', 'brooch', 'brooches',
                          'tie pin', 'tie clip', 'cufflink', 'cufflinks']
        
        # Check if any category keyword is present
        for keyword in category_keywords:
            if keyword in message_lower:
                # Check if this is actually asking about the category
                category_phrases = [keyword, keyword + 's', keyword.replace(' ', '')]
                for phrase in category_phrases:
                    if phrase in message_lower and phrase not in [cat.lower() for cat in available_categories]:
                        if available_categories:
                            return ChatResponse(
                                response=f"❌ Sorry, we don't currently have {keyword.title()}{'s' if not keyword.endswith('s') else ''} in our collection. Our available categories are: {', '.join(sorted(available_categories))}.",
                                products=[]
                            )
                        break
        
        # Also check detected category against available categories
        if detected_category and detected_category not in available_categories and available_categories:
            return ChatResponse(
                response=f"❌ Sorry, we don't currently have {detected_category}s in our collection. Our available categories are: {', '.join(sorted(available_categories))}.",
                products=[]
            )

        # Check if it's a product search query
        product_keywords = ['show', 'find', 'search', 'looking for', 'necklace', 'ring', 'earring', 
                          'bracelet', 'gold', 'silver', 'diamond', 'jewelry', 'product', 'similar']
        
        if any(keyword in message_lower for keyword in product_keywords) or is_price_query:
            # Detect category from message
            detected_category = self.extract_category_from_text(message)
            normalized_category = normalize_category(detected_category) if detected_category else None
            
            # Search for products with category filter
            products = self.search_products_by_text(message, k=6, category_filter=normalized_category)
            
            # Log the search results and category information
            logger.info(f"Search query: {message}")
            logger.info(f"Detected category: {detected_category}")
            logger.info(f"Normalized category: {normalized_category}")
            logger.info(f"Found {len(products)} products before filtering")
            
            if products:
                # For non-price product searches
                category_display = detected_category or 'product'
                if len(products) == 1:
                    product = products[0]
                    if is_price_query:
                        response = f"The price of the {product['name']} is ${product['price']:.2f}."
                    else:
                        response = f"I found this {category_display} matching your search:"
                else:
                    if is_price_query:
                        response = f"I found {len(products)} {category_display}s. Here are their prices:\n"
                        for i, product in enumerate(products, 1):
                            response += f"{i}. {product['name']} - ${product['price']:.2f}\n"
                    else:
                        response = f"I found {len(products)} {category_display}s matching your search:"
                
                # Log the final response
                logger.info(f"Response: {response}")
                logger.info(f"Returning {len(products)} products")
                for product in products:
                    logger.info(f"Product: {product['name']} ({product['category']})")
                
                # Update last shown products for context
                self.last_shown_products = products
                
                return ChatResponse(response=response, products=products)
            else:
                if normalized_category:
                    response = f"I couldn't find any {detected_category}s matching your search. Would you like to browse other {detected_category}s or try a different search term?"
                else:
                    response = "I couldn't find any products matching your search. Would you like to browse our featured items or try a different search term?"
                
                # Log the no results case
                logger.info(f"No products found for query: {message}")
                return ChatResponse(response=response, products=[])
        
        # Check for gift suggestions first
        gift_response = self.handle_gift_suggestions(message)
        if gift_response:
            return gift_response
            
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
    """Handle image upload with optional text query and automatic category detection"""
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
        
        # Extract category from query if provided
        detected_category = None
        if query:
            detected_category = bot.extract_category_from_text(query)
            logger.info(f"Detected category from query '{query}': {detected_category}")
        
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
        
        # Search for similar products with category detection
        # Auto-detect category from image unless explicitly specified in query
        auto_detect = detected_category is None
        products = bot.search_products_by_image(image, k=5, category=detected_category, auto_detect_category=auto_detect)
        
        # If we found products, return them
        if products:
            # Determine the actual category from results for response message
            result_category = None
            if products:
                # Get the most common category from results
                categories = [p.get('category', '').lower() for p in products if p.get('category')]
                if categories:
                    from collections import Counter
                    result_category = Counter(categories).most_common(1)[0][0]
            
            # Generate appropriate response message
            if products[0]['similarity_score'] > 0.7:
                if result_category:
                    response = f"Found an exact {result_category} match!"
                else:
                    response = "Found an exact match!"
            else:
                if result_category:
                    response = f"Found similar {result_category}s:"
                else:
                    response = "Found similar products:"
            
            # Log the found products
            logger.info(f"Found {len(products)} similar products. Top similarity score: {products[0]['similarity_score']}. Category: {result_category}")
            
            # Ensure each product has image_url field
            for product in products:
                if 'image_path' in product and not 'image_url' in product:
                    product['image_url'] = product['image_path']
                # Check if image_url is a filename that exists in the images folder
                if 'image_url' in product and not product['image_url'].startswith(('http', 'static/', 'images/')):
                    image_filename = product['image_url']
                    if os.path.exists(os.path.join('images', image_filename)):
                        product['image_url'] = f'images/{image_filename}'
            
            # Update the last detected category and context
            if auto_detect and result_category:
                bot.last_detected_category = result_category
            
            # Update last_shown_products for context tracking
            bot.last_shown_products = products
            
            return {
                "response": response,
                "products": products,
                "query": query,
                "detected_category": result_category,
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
                    
                    # Try search again after rebuilding with auto-detection
                    products = bot.search_products_by_image(image, k=5, category=detected_category, auto_detect_category=auto_detect)
                    
                    if products:
                        logger.info(f"Found {len(products)} products after rebuilding index")
                        
                        # Determine the actual category from results
                        result_category = None
                        if products:
                            categories = [p.get('category', '').lower() for p in products if p.get('category')]
                            if categories:
                                from collections import Counter
                                result_category = Counter(categories).most_common(1)[0][0]
                        
                        # Ensure each product has image_url field
                        for product in products:
                            if 'image_path' in product and not 'image_url' in product:
                                product['image_url'] = product['image_path']
                            # Check if image_url is a filename that exists in the images folder
                            if 'image_url' in product and not product['image_url'].startswith(('http', 'static/', 'images/')):
                                image_filename = product['image_url']
                                if os.path.exists(os.path.join('images', image_filename)):
                                    product['image_url'] = f'images/{image_filename}'
                        
                        if result_category:
                            response = f"After updating our catalog, I found these similar {result_category}s:"
                        else:
                            response = "After updating our catalog, I found these similar products:"
                        
                        # Update the last detected category and context
                        if auto_detect and result_category:
                            bot.last_detected_category = result_category
                        
                        # Update last_shown_products for context tracking
                        bot.last_shown_products = products
                        
                        return {
                            "response": response,
                            "products": products,
                            "query": query,
                            "detected_category": result_category,
                            "image_path": f"static/images/uploaded/{filename}"
                        }
            
            # If still no products, return a helpful message
            if detected_category:
                response = f"I couldn't find similar {detected_category}s for this image. Would you like to browse our {detected_category} collection?"
            else:
                response = "I couldn't find similar products for this image. Would you like to browse our featured items?"
            
            # Update last_shown_products even when no products found (empty list)
            bot.last_shown_products = []
            
            return {
                "response": response,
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