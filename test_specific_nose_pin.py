#!/usr/bin/env python3
"""
Test specifically for the "nose pin" category issue reported by the user.
This test verifies that the chatbot correctly handles requests for non-existent categories.
"""

import requests
import json
import sys

def test_nose_pin_handling():
    """Test that 'nose pin' is correctly identified as a non-existent category."""
    
    print("🎯 Testing specific 'nose pin' category handling...")
    
    # Test data
    test_message = "show me nose pin"
    
    try:
        # Send request to chatbot
        response = requests.post(
            "http://localhost:8000/chat",
            json={"message": test_message}
        )
        
        if response.status_code == 200:
            result = response.json()
            
            print(f"\n📨 Query: '{test_message}'")
            print(f"🤖 Response: {result.get('response', 'No response')}")
            
            # Check if response indicates nose pin is not available
            response_text = result.get('response', '').lower()
            products = result.get('products', [])
            
            if "nose pin" in response_text and "don't currently have" in response_text:
                print("✅ PASS: Correctly identified 'nose pin' as non-existent")
                print("✅ PASS: Provided appropriate unavailable category message")
                return True
            elif len(products) > 0 and any("nose" not in str(product).lower() for product in products):
                print("❌ FAIL: Returned unrelated products instead of unavailable message")
                return False
            else:
                print("❓ UNCLEAR: Response doesn't clearly indicate category status")
                return False
                
        else:
            print(f"❌ API Error: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_existing_categories_still_work():
    """Verify that existing categories still work correctly."""
    
    print("\n🎯 Testing existing categories still work...")
    
    test_cases = [
        "show me rings",
        "necklaces", 
        "earrings",
        "bracelets"
    ]
    
    all_passed = True
    
    for test_message in test_cases:
        try:
            response = requests.post(
                "http://localhost:8000/chat",
                json={"message": test_message}
            )
            
            if response.status_code == 200:
                result = response.json()
                products = result.get('products', [])
                
                if len(products) > 0:
                    print(f"✅ '{test_message}' - Found {len(products)} products")
                else:
                    print(f"❌ '{test_message}' - No products found")
                    all_passed = False
            else:
                print(f"❌ '{test_message}' - API Error: {response.status_code}")
                all_passed = False
                
        except Exception as e:
            print(f"❌ '{test_message}' - Error: {e}")
            all_passed = False
    
    return all_passed

if __name__ == "__main__":
    print("🧪 Testing Non-Existent Category Handling")
    print("=" * 50)
    
    # Test nose pin specifically
    nose_pin_result = test_nose_pin_handling()
    
    # Test existing categories still work
    existing_result = test_existing_categories_still_work()
    
    print("\n" + "=" * 50)
    print("📊 Test Summary:")
    print(f"Nose Pin Handling: {'✅ PASS' if nose_pin_result else '❌ FAIL'}")
    print(f"Existing Categories: {'✅ PASS' if existing_result else '❌ FAIL'}")
    
    if nose_pin_result and existing_result:
        print("🎉 All tests passed!")
        sys.exit(0)
    else:
        print("❌ Some tests failed")
        sys.exit(1)