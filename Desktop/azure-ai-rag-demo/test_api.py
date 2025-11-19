#!/usr/bin/env python3
"""
API Test Script - Checks if server is running and tests all endpoints
"""
import json
import time

import requests


def test_server_connection():
    """Test if the server is running"""
    print("🔍 Checking if server is running...")
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code == 200:
            print("✅ Server is running and responding!")
            return True
        else:
            print(f"❌ Server responded with status: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running. Please start it with:")
        print("   uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False


def test_endpoints():
    """Test all API endpoints"""
    print("\n🧪 Testing API endpoints...")

    endpoints = [
        {
            "name": "Health Check",
            "method": "GET",
            "url": "http://localhost:8000/health",
            "data": None,
        },
        {
            "name": "Root Endpoint",
            "method": "GET",
            "url": "http://localhost:8000/",
            "data": None,
        },
        {
            "name": "Query Endpoint",
            "method": "POST",
            "url": "http://localhost:8000/query",
            "data": {"question": "What is Retrieval Augmented Generation?"},
        },
        {
            "name": "Feedback Endpoint",
            "method": "POST",
            "url": "http://localhost:8000/feedback",
            "data": {"feedback": "This API is working great!", "rating": 5},
        },
    ]

    for endpoint in endpoints:
        print(f"\n📡 Testing {endpoint['name']}...")
        try:
            if endpoint["method"] == "GET":
                response = requests.get(endpoint["url"], timeout=10)
            else:
                response = requests.post(
                    endpoint["url"], json=endpoint["data"], timeout=10
                )

            if response.status_code == 200:
                print(f"   ✅ SUCCESS: {endpoint['name']}")
                print(f"   📊 Response: {json.dumps(response.json(), indent=2)}")
            else:
                print(
                    f"   ❌ FAILED: {endpoint['name']} - Status {response.status_code}"
                )
                print(f"   💬 Response: {response.text}")

        except Exception as e:
            print(f"   ❌ ERROR: {endpoint['name']} - {e}")


def main():
    print("🚀 Azure AI RAG Demo - API Test Suite")
    print("=" * 50)

    if test_server_connection():
        test_endpoints()

        print("\n" + "=" * 50)
        print("🎉 API Testing Complete!")
        print("\n🌐 Visit http://localhost:8000/docs for interactive API documentation")
    else:
        print("\n💡 To start the server, run:")
        print("   cd ~/Desktop/azure-ai-rag-demo")
        print("   source venv/bin/activate")
        print("   uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
