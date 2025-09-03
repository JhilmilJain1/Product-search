import requests
import json

def test_category_queries():
    """Test the category listing functionality"""
    base_url = "http://localhost:8000"
    
    # Test queries for category listing
    test_queries = [
        "what categories do you have",
        "what jewelry do you sell",
        "what types of jewelry are available",
        "show me all categories",
        "what products do you have",
        "tell me about your jewelry types",
        "necklaces",
        "rings",
        "earrings",
        "bracelets"
    ]
    
    print("🧪 Testing Category Listing Functionality")
    print("=" * 50)
    
    for query in test_queries:
        try:
            response = requests.post(
                f"{base_url}/chat",
                json={"message": query},
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"\nQuery: '{query}'")
                print(f"Response: {data['response']}")
                print("-" * 50)
            else:
                print(f"Error for query '{query}': {response.status_code}")
                
        except Exception as e:
            print(f"Error testing query '{query}': {e}")
    
    print("\n✅ Category listing tests completed!")

if __name__ == "__main__":
    test_category_queries()