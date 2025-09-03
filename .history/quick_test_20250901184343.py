#!/usr/bin/env python3
"""
Quick test to verify non-existent category handling works correctly.
"""

import requests
import json

def test_api():
    base_url = "http://localhost:8000"
    
    # Test 1: Non-existent category (nose pin)
    print("🎯 Testing non-existent category: nose pin")
    try:
        response = requests.post(f"{base_url}/chat", json={"message": "show me nose pin"})
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Response: {data.get('response')}")
            print(f"✅ Products: {len(data.get('products', []))}")
            
            # Check if it correctly identifies nose pin as unavailable
            if "nose pin" in data.get('response', '').lower() and "don't currently have" in data.get('response', '').lower():
                print("✅ Correctly identified nose pin as non-existent")
            else:
                print("❌ Did not correctly identify nose pin as non-existent")
        else:
            print(f"❌ Status: {response.status_code}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    print("\n" + "-" * 50 + "\n")
    
    # Test 2: Existing category (rings)
    print("🎯 Testing existing category: rings")
    try:
        response = requests.post(f"{base_url}/chat", json={"message": "show me rings"})
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Response: {data.get('response')}")
            print(f"✅ Products: {len(data.get('products', []))}")
            
            if len(data.get('products', [])) > 0:
                print("✅ Correctly found rings")
            else:
                print("❌ Did not find rings")
        else:
            print(f"❌ Status: {response.status_code}")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_api()