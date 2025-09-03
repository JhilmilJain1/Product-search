#!/usr/bin/env python3
"""
Final test script to verify category listing functionality
"""
import requests
import json

def test_category_listing():
    """Test the category listing functionality comprehensively"""
    base_url = "http://localhost:8000"
    
    test_queries = [
        "what categories do you have",
        "what jewelry do you sell", 
        "what types of jewelry are available",
        "show me all categories",
        "tell me about your jewelry categories",
        "list all jewelry categories",
        "what kinds of jewelry do you carry"
    ]
    
    print("🔍 Testing Category Listing Functionality")
    print("=" * 50)
    
    success_count = 0
    total_count = len(test_queries)
    
    for query in test_queries:
        try:
            response = requests.post(
                f"{base_url}/chat",
                json={"message": query}
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get("response", "")
                
                # Check if it's a category listing response
                is_category_response = any(keyword in response_text.lower() for keyword in [
                    "categories", "necklaces", "earrings", "bracelets", "rings"
                ]) and "available" in response_text.lower()
                
                print(f"✅ Query: '{query}'")
                print(f"   Response type: {'Category listing' if is_category_response else 'Product search'}")
                print(f"   Response: {response_text[:100]}...")
                print()
                
                if is_category_response:
                    success_count += 1
                    
            else:
                print(f"❌ Query: '{query}' - HTTP {response.status_code}")
                
        except Exception as e:
            print(f"❌ Query: '{query}' - Error: {e}")
    
    print(f"\n📊 Results: {success_count}/{total_count} category queries handled correctly")
    
    if success_count == total_count:
        print("🎉 All category queries are working correctly!")
    else:
        print(f"⚠️ {total_count - success_count} queries still handled by product search")

if __name__ == "__main__":
    test_category_listing()