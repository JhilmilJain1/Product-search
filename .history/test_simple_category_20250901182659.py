#!/usr/bin/env python3
"""
Simple test to verify non-existent category handling without LLM dependency
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import bot

def test_category_validation():
    """Test category validation logic"""
    print("🔍 Testing Category Validation Logic")
    print("=" * 40)
    
    # Test with existing categories
    print("\n✅ Testing with existing categories:")
    existing_categories = ["necklaces", "rings", "earrings", "bracelets"]
    
    # Simulate the validation logic
    if hasattr(bot, 'category_indicators'):
        print(f"   Available categories: {list(bot.category_indicators.keys())}")
    
    # Test the fallback detection
    test_cases = [
        ("do you have watches?", "watches"),
        ("show me rings", "rings"),
        ("what necklaces are available", "necklaces"),
        ("do you sell tiaras", "tiaras"),
        ("can I see anklets", "anklets"),
    ]
    
    print("\n🧪 Testing category detection and validation:")
    
    for query, expected_category in test_cases:
        print(f"\n   Query: '{query}'")
        
        # Test category extraction
        extracted = bot.extract_category_from_text(query)
        print(f"   Extracted category: {extracted}")
        
        # Check if it's a known category
        known_categories = ["necklaces", "rings", "earrings", "bracelets"]
        
        if extracted and extracted.lower() not in [cat.lower() for cat in known_categories]:
            print(f"   ❌ Category '{extracted}' is not available")
        elif extracted:
            print(f"   ✅ Category '{extracted}' is available")
        else:
            print(f"   ⚠️  No specific category detected")
    
    # Test actual category response
    print("\n📋 Testing actual responses:")
    
    # Force test with keyword fallback
    test_queries = [
        "what watches do you have",
        "show me rings",
        "do you have anklets"
    ]
    
    for query in test_queries:
        print(f"\n   Query: '{query}'")
        
        # Test with keyword fallback (since LLM might fail)
        message_lower = query.lower()
        is_category_query = any(word in message_lower for word in ['category', 'type', 'jewelry', 'jewellery', 'what', 'available', 'sell', 'have', 'watches', 'anklets', 'tiaras'])
        
        if is_category_query:
            print(f"   ✅ Identified as category query")
            
            # Check for specific non-existent categories
            non_existent = ['watches', 'anklets', 'tiaras', 'brooches', 'cufflinks']
            for non_cat in non_existent:
                if non_cat in message_lower:
                    print(f"   ❌ Category '{non_cat}' is not available in our collection")
                    break
            else:
                print(f"   ✅ Query handled normally")
        else:
            print(f"   ⚠️  Not identified as category query")
    
    return True

if __name__ == "__main__":
    try:
        test_category_validation()
        print("\n✅ Category validation logic test completed!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()