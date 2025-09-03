#!/usr/bin/env python3
"""
Test script to verify LLM-based context understanding without keyword dependency
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import bot

def test_llm_context_understanding():
    """Test LLM-based context understanding"""
    print("🧪 Testing LLM-based context understanding...")
    print("=" * 60)
    
    # Test 1: Show products first
    print("\n1. Searching for rings to establish context...")
    response1 = bot.process_chat_message("show me rings")
    print(f"Response: {response1.response}")
    print(f"Products shown: {len(response1.products)}")
    
    if not response1.products:
        print("❌ No products found, cannot test context")
        return False
    
    # Test various context queries without keywords
    test_queries = [
        "tell me its price",
        "what's this",
        "how much is that",
        "describe it",
        "tell me more",
        "what are these",
        "give me details",
        "explain this",
        "show me more info"
    ]
    
    print(f"\n2. Testing {len(test_queries)} context queries...")
    
    success_count = 0
    for i, query in enumerate(test_queries, 1):
        print(f"\n2.{i} Testing: '{query}'")
        
        # Check if context understanding works
        context_intent = bot.understand_context_intent(query)
        
        if context_intent:
            print(f"   ✅ Context detected: {context_intent}")
            
            # Test actual response
            response = bot.process_chat_message(query)
            if response.products:
                print(f"   ✅ Context response: {response.response[:100]}...")
                success_count += 1
            else:
                print(f"   ❌ No products returned in response")
        else:
            print(f"   ⚠️  No context detected (this might be expected for some queries)")
    
    # Test 3: Test non-context queries
    print(f"\n3. Testing non-context queries...")
    non_context_queries = [
        "show me necklaces",
        "find bracelets",
        "hello",
        "what categories do you have"
    ]
    
    for query in non_context_queries:
        print(f"\n3. Testing: '{query}'")
        context_intent = bot.understand_context_intent(query)
        
        if context_intent:
            print(f"   ⚠️  Context detected when shouldn't: {context_intent}")
        else:
            print(f"   ✅ Correctly identified as non-context query")
    
    print(f"\n" + "=" * 60)
    print(f"📊 Results: {success_count}/{len(test_queries)} context queries handled correctly")
    
    # Test 4: Verify keyword independence
    print(f"\n4. Testing keyword independence...")
    
    # Test with creative phrasings that don't use obvious keywords
    creative_queries = [
        "I'm curious about the cost",
        "Can you elaborate on what you just showed me",
        "What's the damage",
        "Give me the breakdown",
        "I want to know more about that piece"
    ]
    
    creative_success = 0
    for query in creative_queries:
        print(f"\n4. Testing: '{query}'")
        context_intent = bot.understand_context_intent(query)
        
        if context_intent:
            print(f"   ✅ Creative query handled: {context_intent}")
            creative_success += 1
        else:
            print(f"   ⚠️  Creative query not handled (expected for some)")
    
    print(f"\n🎉 LLM-based context understanding test completed!")
    print(f"   Standard queries: {success_count}/{len(test_queries)}")
    print(f"   Creative queries: {creative_success}/{len(creative_queries)}")
    
    return success_count > 0

if __name__ == "__main__":
    try:
        success = test_llm_context_understanding()
        if success:
            print("\n✅ LLM-based context understanding is working!")
        else:
            print("\n❌ Some issues detected with context understanding")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()