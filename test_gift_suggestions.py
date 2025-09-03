#!/usr/bin/env python3
"""
Test script to verify gift suggestion functionality
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import EcommerceBot
import asyncio
from database_setup import setup_database

def test_gift_suggestions():
    """Test the gift suggestion functionality"""
    print("🎁 Testing Gift Suggestion Feature...")
    
    # Ensure database is set up
    try:
        setup_database()
        print("✅ Database setup completed")
    except Exception as e:
        print(f"❌ Database setup failed: {e}")
        return
    
    # Initialize bot
    try:
        bot = EcommerceBot()
        print("✅ Bot initialized successfully")
    except Exception as e:
        print(f"❌ Bot initialization failed: {e}")
        return
    
    # Test gift-related queries
    test_queries = [
        "suggest me something to gift",
        "I want to gift jewelry to my friend",
        "recommend a birthday present",
        "what jewelry makes a good anniversary gift?",
        "suggest something special for my wife"
    ]
    
    print("\n🧪 Testing gift suggestion queries:")
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        try:
            response = bot.process_chat_message(query)
            if response.products:
                print(f"✅ Found {len(response.products)} products")
                print(f"Response: {response.response[:100]}...")
                for product in response.products[:3]:  # Show first 3
                    print(f"  - {product['name']} (${product['price']:.2f})")
            else:
                print(f"⚠️ No products found")
                print(f"Response: {response.response}")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_gift_suggestions()