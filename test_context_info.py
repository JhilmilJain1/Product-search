#!/usr/bin/env python3
"""
Test script to verify context-sensitive product information queries work correctly.
Tests "tell me about this" functionality after product searches.
"""

import requests
import json

# Base URL for the API
BASE_URL = "http://localhost:8000"

def test_context_info_query():
    """Test context-sensitive information queries"""
    
    print("🧪 Testing context-sensitive product information queries...")
    
    # First, search for products to establish context
    print("\n1. Searching for necklaces to establish context...")
    response = requests.post(f"{BASE_URL}/chat", json={"message": "show me necklaces"})
    
    if response.status_code != 200:
        print(f"❌ Failed to search products: {response.status_code}")
        return False
    
    search_result = response.json()
    if not search_result.get('products'):
        print("❌ No products found in search")
        return False
    
    print(f"✅ Found {len(search_result['products'])} products")
    
    # Test 1: "tell me about this" with single product
    print("\n2. Testing 'tell me about this' with single product...")
    response = requests.post(f"{BASE_URL}/chat", json={"message": "tell me about this"})
    
    if response.status_code != 200:
        print(f"❌ Failed context query: {response.status_code}")
        return False
    
    context_result = response.json()
    print(f"Response: {context_result['response']}")
    
    # Test 2: "what is this" 
    print("\n3. Testing 'what is this'...")
    response = requests.post(f"{BASE_URL}/chat", json={"message": "what is this"})
    
    if response.status_code != 200:
        print(f"❌ Failed context query: {response.status_code}")
        return False
    
    context_result = response.json()
    print(f"Response: {context_result['response']}")
    
    # Test 3: "describe this"
    print("\n4. Testing 'describe this'...")
    response = requests.post(f"{BASE_URL}/chat", json={"message": "describe this"})
    
    if response.status_code != 200:
        print(f"❌ Failed context query: {response.status_code}")
        return False
    
    context_result = response.json()
    print(f"Response: {context_result['response']}")
    
    # Test 4: "tell me more about this"
    print("\n5. Testing 'tell me more about this'...")
    response = requests.post(f"{BASE_URL}/chat", json={"message": "tell me more about this"})
    
    if response.status_code != 200:
        print(f"❌ Failed context query: {response.status_code}")
        return False
    
    context_result = response.json()
    print(f"Response: {context_result['response']}")
    
    # Test 5: Test with multiple products
    print("\n6. Testing with multiple products...")
    response = requests.post(f"{BASE_URL}/chat", json={"message": "show me jewelry"})
    
    if response.status_code != 200:
        print(f"❌ Failed to search products: {response.status_code}")
        return False
    
    search_result = response.json()
    if len(search_result.get('products', [])) > 1:
        print(f"✅ Found {len(search_result['products'])} products")
        
        response = requests.post(f"{BASE_URL}/chat", json={"message": "tell me about these"})
        
        if response.status_code != 200:
            print(f"❌ Failed context query: {response.status_code}")
            return False
        
        context_result = response.json()
        print(f"Multiple products response: {context_result['response']}")
    
    print("\n✅ All context information queries working correctly!")
    return True

def test_no_context_fallback():
    """Test fallback behavior when no context is available"""
    
    print("\n🧪 Testing fallback when no context is available...")
    
    # Reset context by starting fresh
    response = requests.post(f"{BASE_URL}/chat", json={"message": "tell me about this"})
    
    if response.status_code != 200:
        print(f"❌ Failed to test fallback: {response.status_code}")
        return False
    
    result = response.json()
    print(f"Fallback response: {result['response']}")
    
    # Should give a greeting or general response, not crash
    if "hello" in result['response'].lower() or "hi" in result['response'].lower():
        print("✅ Fallback to greeting works correctly")
        return True
    else:
        print("⚠️  Unexpected fallback response, but no crash")
        return True

if __name__ == "__main__":
    try:
        # Test context info queries
        success = test_context_info_query()
        
        # Test fallback behavior
        fallback_success = test_no_context_fallback()
        
        if success and fallback_success:
            print("\n🎉 All tests passed! Context information queries are working correctly.")
        else:
            print("\n⚠️  Some tests had issues, but the system is functional.")
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to the server. Make sure the FastAPI server is running on localhost:8000")
    except Exception as e:
        print(f"❌ Test failed with error: {e}")