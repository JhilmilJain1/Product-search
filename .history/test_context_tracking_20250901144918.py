#!/usr/bin/env python3
"""
Test script to verify context tracking for price queries
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import bot

def test_context_tracking():
    """Test the context tracking functionality"""
    print("🧪 Testing context tracking for price queries...")
    print("=" * 50)
    
    # Test 1: Show products first
    print("\n1. Testing: 'show me ring'")
    response1 = bot.process_chat_message("show me ring")
    print(f"Response: {response1.response}")
    print(f"Products shown: {len(response1.products)}")
    if response1.products:
        print(f"First product: {response1.products[0]['name']} - ${response1.products[0]['price']:.2f}")
    
    # Test 2: Ask for price using context
    print("\n2. Testing: 'tell me its price'")
    response2 = bot.process_chat_message("tell me its price")
    print(f"Response: {response2.response}")
    print(f"Products returned: {len(response2.products)}")
    
    # Test 3: Show multiple products
    print("\n3. Testing: 'show me jewelry'")
    response3 = bot.process_chat_message("show me jewelry")
    print(f"Response: {response3.response}")
    print(f"Products shown: {len(response3.products)}")
    
    # Test 4: Ask for prices of all shown products
    print("\n4. Testing: 'what are their prices'")
    response4 = bot.process_chat_message("what are their prices")
    print(f"Response: {response4.response}")
    print(f"Products returned: {len(response4.products)}")
    
    # Test 5: Test with gift suggestions
    print("\n5. Testing gift suggestions context")
    response5 = bot.process_chat_message("suggest a gift")
    print(f"Response: {response5.response}")
    print(f"Products suggested: {len(response5.products)}")
    
    # Test 6: Ask for price after gift suggestions
    print("\n6. Testing: 'how much is it'")
    response6 = bot.process_chat_message("how much is it")
    print(f"Response: {response6.response}")
    print(f"Products returned: {len(response6.products)}")
    
    print("\n" + "=" * 50)
    print("✅ Context tracking test completed!")

if __name__ == "__main__":
    test_context_tracking()