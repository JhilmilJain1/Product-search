import requests
import json

def test_all_products_context():
    """Test context handling for all products"""
    base_url = "http://localhost:8000"
    
    print("=== Testing Context for All Products ===\n")
    
    # Test 1: Multiple products - necklaces
    print("1. Testing with necklaces...")
    response = requests.post(f"{base_url}/chat", json={"message": "show me necklaces"})
    data = response.json()
    products = data.get('products', [])
    print(f"   Found {len(products)} necklaces")
    
    # Ask about all of them
    response = requests.post(f"{base_url}/chat", json={"message": "tell me about all of these"})
    info_data = response.json()
    print(f"   Response: {info_data.get('response', 'No response')[:100]}...")
    
    # Test 2: Multiple products - earrings
    print("\n2. Testing with earrings...")
    response = requests.post(f"{base_url}/chat", json={"message": "show me earrings"})
    data = response.json()
    products = data.get('products', [])
    print(f"   Found {len(products)} earrings")
    
    # Ask about them using different phrases
    phrases = ["tell me about all of these", "describe these products", "what are these"]
    for phrase in phrases:
        print(f"   Testing phrase: '{phrase}'")
        response = requests.post(f"{base_url}/chat", json={"message": phrase})
        info_data = response.json()
        if 'products' in info_data:
            print(f"   ✓ Returned {len(info_data['products'])} products with details")
        else:
            print(f"   ✗ No products returned")
    
    # Test 3: Single product
    print("\n3. Testing with single product...")
    response = requests.post(f"{base_url}/chat", json={"message": "show me bracelets"})
    data = response.json()
    products = data.get('products', [])
    if products:
        print(f"   Found {len(products)} bracelet")
        
        # Ask about it
        response = requests.post(f"{base_url}/chat", json={"message": "tell me about this"})
        info_data = response.json()
        print(f"   Response: {info_data.get('response', 'No response')[:100]}...")
    
    print("\n=== All Tests Complete ===")

if __name__ == "__main__":
    test_all_products_context()