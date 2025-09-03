#!/usr/bin/env python3
"""
Test script to verify context tracking with specific scenarios
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import bot

def test_specific_context():
    """Test specific context scenarios"""
    print("🧪 Testing specific context scenarios...")
    print("=" * 60)
    
    # Test the exact scenario from the user's issue
    print("\n1. Testing: 'show me ring'")
    response1 = bot.process_chat_message("show me ring")
    print(f"Response: {response1.response}")
    print(f"Products shown: {len(response1.products)}")
    if response1.products:
        print(f"First product: {response1.products[0]['name']} - ${response1.products[0]['price']:.2f}")
    
    print(f"Context stored: {len(bot.last_shown_products)} products")
    
    # Test the exact follow-up from user
    print("\n2. Testing: 'tell me its price' (should return ring price)")
    response2 = bot.process_chat_message("tell me its price")
    print(f"Response: {response2.response}")
    print(f"Products returned: {len(response2.products)}")
    if response2.products:
        for product in response2.products:
            print(f"  - {product['name']} - ${product['price']:.2f}")
    
    # Test another context phrase
    print("\n3. Testing: 'what's the price of this' (should return ring price)")
    response3 = bot.process_chat_message("what's the price of this")
    print(f"Response: {response3.response}")
    print(f"Products returned: {len(response3.products)}")
    if response3.products:
        for product in response3.products:
            print(f"  - {product['name']} - ${product['price']:.2f}")
    
    # Test with "that"
    print("\n4. Testing: 'how much is that' (should return ring price)")
    response4 = bot.process_chat_message("how much is that")
    print(f"Response: {response4.response}")
    print(f"Products returned: {len(response4.products)}")
    if response4.products:
        for product in response4.products:
            print(f"  - {product['name']} - ${product['price']:.2f}")
    
    print("\n" + "=" * 60)
    
    # Verify the context detection logic
    print("\n🔍 Context Detection Analysis:")
    test_phrases = ["its price", "tell me its price", "what's the price of this", "how much is that", "the price"]
    context_keywords = ['its', "it's", 'this', 'that', 'the']
    price_keywords = ['price', 'cost', 'how much', 'expensive', 'cheap', 'affordable']
    
    for phrase in test_phrases:
        has_context = any(word in phrase.lower() for word in context_keywords)
        has_price = any(word in phrase.lower() for word in price_keywords)
        print(f"  '{phrase}': context={has_context}, price={has_price}")
    
    print("\n✅ Context tracking verification completed!")

if __name__ == "__main__":
    test_specific_context()