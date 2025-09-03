#!/usr/bin/env python3
"""
Test script to verify that non-existent categories like "nose pin" are properly handled
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import EcommerceBot
import logging

# Set up logging to see what's happening
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_nonexistent_categories():
    """Test various non-existent categories"""
    bot = EcommerceBot()
    
    test_cases = [
        "show me nose pin",
        "nose pin",
        "do you have nose pins",
        "nose ring",
        "nose stud",
        "nosepin",
        "anklet",
        "watches",
        "tie pin",
        "brooch"
    ]
    
    print("🧪 Testing Non-Existent Category Detection")
    print("=" * 50)
    
    for test_query in test_cases:
        print(f"\nQuery: '{test_query}'")
        response = bot.process_chat_message(test_query)
        
        # Check if response indicates category doesn't exist
        response_text = response.response.lower()
        if "sorry" in response_text and "don't currently have" in response_text:
            print(f"✅ Correctly identified as non-existent: {response.response}")
        elif "found" in response_text and len(response.products) > 0:
            print(f"⚠️  Returned products instead of category validation: {response.response}")
        else:
            print(f"❓ Response: {response.response}")
    
    print("\n" + "=" * 50)
    print("Test completed!")

def test_existing_categories():
    """Test that existing categories still work"""
    bot = EcommerceBot()
    
    test_cases = [
        "show me necklaces",
        "rings",
        "earrings",
        "bracelets"
    ]
    
    print("\n🧪 Testing Existing Categories")
    print("=" * 50)
    
    for test_query in test_cases:
        print(f"\nQuery: '{test_query}'")
        response = bot.process_chat_message(test_query)
        
        if len(response.products) > 0:
            print(f"✅ Found products: {len(response.products)} items")
        else:
            print(f"❌ No products found: {response.response}")

if __name__ == "__main__":
    test_nonexistent_categories()
    test_existing_categories()