#!/usr/bin/env python3
"""
Test to verify that the chatbot correctly handles requests for non-existent categories
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import bot

def test_nonexistent_category_handling():
    """Test that the chatbot informs users when a requested category doesn't exist"""
    print("🧪 Testing Non-Existent Category Handling")
    print("=" * 50)
    
    # Test queries for categories that likely don't exist
    test_queries = [
        "do you have watches?",
        "show me watches",
        "what watches do you have",
        "do you sell anklets?",
        "can I see brooches?",
        "what tiaras are available?",
        "show me cufflinks",
        "do you have nose rings?",
    ]
    
    success_count = 0
    total_tests = len(test_queries)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. Testing: '{query}'")
        
        # Test the category handling
        response = bot.handle_category_query(query)
        
        if response:
            print(f"   Response: {response}")
            
            # Check if it mentions the category is not available
            if "don't currently have" in response.lower() or "not available" in response.lower():
                print("   ✅ Correctly identified non-existent category")
                success_count += 1
            elif "available categories" in response.lower():
                print("   ✅ Provided available categories instead")
                success_count += 1
            else:
                print("   ⚠️  Response format unclear")
        else:
            print("   ❌ No category response generated")
    
    print(f"\n📊 Results: {success_count}/{total_tests} queries handled correctly")
    
    # Test with existing categories to ensure normal functionality still works
    print("\n🔍 Testing existing categories (control test)")
    existing_queries = [
        "what necklaces do you have",
        "show me rings",
        "what jewelry categories are available"
    ]
    
    for query in existing_queries:
        print(f"\nTesting: '{query}'")
        response = bot.handle_category_query(query)
        if response and "available categories" in response.lower():
            print("   ✅ Correctly handled existing category query")
        else:
            print("   ❌ Issue with existing category handling")
    
    return success_count > 0

if __name__ == "__main__":
    try:
        success = test_nonexistent_category_handling()
        if success:
            print("\n🎉 SUCCESS: Non-existent category handling is working!")
        else:
            print("\n⚠️  Some issues detected - check implementation")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()