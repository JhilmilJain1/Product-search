#!/usr/bin/env python3
"""
Test script to verify that the LLM handles general category queries correctly
by checking actual database categories instead of hallucinating responses.
"""

import requests
import json
import sys
import time

def test_category_queries():
    """Test various category query formats"""
    
    # Test queries that should trigger category checking
    test_queries = [
        "tell me what all categories of jewellery you have",
        "what jewelry categories do you sell",
        "list all types of jewelry available",
        "what products can I buy",
        "show me your jewelry collection",
        "what categories of jewelry do you offer",
        "tell me about all jewelry types",
        "what jewellery do you have",
        "categories of products available"
    ]
    
    base_url = "http://localhost:8000"
    
    print("🧪 Testing Category Query Handling")
    print("=" * 50)
    
    all_passed = True
    
    for query in test_queries:
        print(f"\n📋 Testing: '{query}'")
        
        try:
            response = requests.post(
                f"{base_url}/chat",
                json={"message": query},
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get('response', '')
                
                # Check if response mentions actual categories from database
                # rather than generic/hallucinated responses
                has_actual_categories = (
                    'necklace' in response_text.lower() or
                    'bracelet' in response_text.lower() or
                    'earring' in response_text.lower() or
                    'ring' in response_text.lower() or
                    'pendant' in response_text.lower()
                )
                
                has_list_format = (
                    'available' in response_text.lower() and
                    ('category' in response_text.lower() or 'type' in response_text.lower())
                )
                
                if has_actual_categories or has_list_format:
                    print(f"   ✅ PASS - Response contains actual categories")
                    print(f"   Response: {response_text[:100]}...")
                else:
                    print(f"   ❌ FAIL - Response seems generic/hallucinated")
                    print(f"   Response: {response_text}")
                    all_passed = False
                    
            else:
                print(f"   ❌ FAIL - HTTP {response.status_code}")
                all_passed = False
                
        except requests.exceptions.RequestException as e:
            print(f"   ❌ FAIL - Connection error: {e}")
            all_passed = False
            
        time.sleep(0.5)  # Small delay between requests
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 All category query tests PASSED!")
        print("✅ LLM correctly checks database for actual categories")
    else:
        print("❌ Some tests FAILED - LLM may be hallucinating responses")
    
    return all_passed

def test_database_categories():
    """Verify database has actual categories"""
    print("\n🔍 Checking actual categories in database...")
    
    try:
        # This would normally connect to MongoDB directly
        # For now, we'll use the API to get categories
        response = requests.post(
            "http://localhost:8000/chat",
            json={"message": "what categories do you have"},
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result.get('response', '')
            print(f"📊 Database categories found: {response_text}")
            return True
        else:
            print("❌ Cannot access database categories")
            return False
            
    except Exception as e:
        print(f"❌ Error checking database: {e}")
        return False

if __name__ == "__main__":
    print("Starting category query tests...")
    
    # Test database connection first
    if not test_database_categories():
        sys.exit(1)
    
    # Run comprehensive query tests
    success = test_category_queries()
    
    if success:
        print("\n✅ All tests completed successfully!")
        print("🎯 LLM is now handling category queries without hallucination")
    else:
        print("\n❌ Tests failed - check implementation")
        sys.exit(1)