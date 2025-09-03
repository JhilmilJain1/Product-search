#!/usr/bin/env python3
"""
Test script to verify image upload context tracking works correctly.
This tests the scenario where a user uploads an image and then asks for the price.
"""

import requests
import os
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Test configuration
BASE_URL = "http://localhost:8000"
CHAT_ENDPOINT = f"{BASE_URL}/chat"
UPLOAD_ENDPOINT = f"{BASE_URL}/upload"

def test_image_upload_context():
    """Test that image upload properly sets context for price queries"""
    
    print("Testing image upload context tracking...")
    
    # Test 1: Upload image and check context
    print("\n1. Testing image upload with context tracking...")
    
    # Use a test image (we'll use an existing product image)
    test_image_path = "images/Sapphire Stud Earrings.jpg"
    
    if not os.path.exists(test_image_path):
        print(f"❌ Test image not found: {test_image_path}")
        return False
    
    try:
        # Upload the image
        with open(test_image_path, 'rb') as f:
            files = {'file': ('test_earrings.jpg', f, 'image/jpeg')}
            response = requests.post(UPLOAD_ENDPOINT, files=files)
        
        if response.status_code != 200:
            print(f"❌ Image upload failed: {response.status_code}")
            print(f"Response: {response.text}")
            return False
        
        upload_result = response.json()
        print(f"✅ Image uploaded successfully")
        print(f"Found {len(upload_result.get('products', []))} products")
        
        if upload_result.get('products'):
            for product in upload_result['products']:
                print(f"  - {product['name']} - ${product['price']}")
        
        # Test 2: Ask for price using context
        print("\n2. Testing context-aware price query...")
        
        # Ask "tell me its price" - should return prices of products from the image
        price_response = requests.post(CHAT_ENDPOINT, json={"message": "tell me its price"})
        
        if price_response.status_code != 200:
            print(f"❌ Price query failed: {price_response.status_code}")
            return False
        
        price_result = price_response.json()
        print(f"Price query response: {price_result['response']}")
        
        # Check if the response contains prices for the products that were shown
        if upload_result.get('products'):
            expected_products = upload_result['products']
            response_text = price_result['response'].lower()
            
            # Check if the response mentions the actual products
            found_products = []
            for product in expected_products:
                if product['name'].lower() in response_text:
                    found_products.append(product['name'])
            
            if found_products:
                print(f"✅ Context tracking working! Found {len(found_products)} products in response")
                for name in found_products:
                    print(f"  - {name}")
                return True
            else:
                print("⚠️  Context tracking may not be working - products not found in response")
                print("Expected to see prices for:")
                for product in expected_products:
                    print(f"  - {product['name']}")
                return False
        else:
            print("⚠️  No products found in image upload, skipping context test")
            return True
            
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        return False

def test_direct_image_context():
    """Test direct chat with image context"""
    
    print("\n3. Testing direct image search context...")
    
    # First, let's do a text search to show some products
    search_response = requests.post(CHAT_ENDPOINT, json={"message": "show me earrings"})
    
    if search_response.status_code == 200:
        search_result = search_response.json()
        print(f"Text search found products: {search_result['response']}")
        
        # Now ask for price - should use context from the search
        price_response = requests.post(CHAT_ENDPOINT, json={"message": "how much are they"})
        if price_response.status_code == 200:
            price_result = price_response.json()
            print(f"Context price response: {price_result['response']}")
            return True
    
    return False

if __name__ == "__main__":
    print("🧪 Testing Image Upload Context Tracking")
    print("=" * 50)
    
    # Check if server is running
    try:
        health_response = requests.get(f"{BASE_URL}/health", timeout=5)
        if health_response.status_code != 200:
            print("❌ Server not running. Please start the server first.")
            sys.exit(1)
    except requests.exceptions.RequestException:
        print("❌ Cannot connect to server. Please ensure it's running on http://localhost:8000")
        sys.exit(1)
    
    success = test_image_upload_context()
    test_direct_image_context()
    
    if success:
        print("\n✅ Image context tracking tests completed successfully!")
    else:
        print("\n⚠️  Some tests may need attention - check the output above")