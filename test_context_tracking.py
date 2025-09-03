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
        for i, product in enumerate(response1.products):
            print(f"  {i+1}. {product['name']} - ${product['price']:.2f} ({product['category']})")
    
    # Check if context was stored
    print(f"Last shown products count: {len(bot.last_shown_products)}")
    
    # Test 2: Ask for price using context
    print("\n2. Testing: 'tell me its price'")
    response2 = bot.process_chat_message("tell me its price")
    print(f"Response: {response2.response}")
    print(f"Products returned: {len(response2.products)}")
    if response2.products:
        for i, product in enumerate(response2.products):
            print(f"  {i+1}. {product['name']} - ${product['price']:.2f} ({product['category']})")
    
    # Test 3: Show specific product
    print("\n3. Testing: 'show me Diamond Solitaire Ring'")
    response3 = bot.process_chat_message("show me Diamond Solitaire Ring")
    print(f"Response: {response3.response}")
    print(f"Products shown: {len(response3.products)}")
    if response3.products:
        for i, product in enumerate(response3.products):
            print(f"  {i+1}. {product['name']} - ${product['price']:.2f} ({product['category']})")
    
    # Test 4: Ask for price of specific product
    print("\n4. Testing: 'how much is the Diamond Solitaire Ring'")
    response4 = bot.process_chat_message("how much is the Diamond Solitaire Ring")
    print(f"Response: {response4.response}")
    print(f"Products returned: {len(response4.products)}")
    if response4.products:
        for i, product in enumerate(response4.products):
            print(f"  {i+1}. {product['name']} - ${product['price']:.2f} ({product['category']})")
    
    # Test 5: Test with gift suggestions
    print("\n5. Testing gift suggestions context")
    response5 = bot.process_chat_message("suggest a gift")
    print(f"Response: {response5.response}")
    print(f"Products suggested: {len(response5.products)}")
    if response5.products:
        for i, product in enumerate(response5.products[:3]):  # Show first 3
            print(f"  {i+1}. {product['name']} - ${product['price']:.2f} ({product['category']})")
    
    # Test 6: Ask for price after gift suggestions
    print("\n6. Testing: 'tell me the price of the first one'")
    response6 = bot.process_chat_message("tell me the price of the first one")
    print(f"Response: {response6.response}")
    print(f"Products returned: {len(response6.products)}")
    
    print("\n" + "=" * 50)
    print("✅ Context tracking test completed!")

if __name__ == "__main__":
    test_context_tracking()