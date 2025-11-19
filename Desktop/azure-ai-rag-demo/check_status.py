import os
import sys

print("📊 PROJECT STATUS")
print("=" * 30)

# Check files
files = [
    "backend/app/main.py",
    "backend/app/rag_engine.py",
    "backend/app/responsible_ai.py",
    "models/sentiment_model.py",
    "requirements.txt",
    "venv/bin/activate",
]

for file in files:
    if os.path.exists(file):
        print(f"✅ {file}")
    else:
        print(f"❌ {file}")

print(f"\n📁 Project location: {os.getcwd()}")
print("🚀 Next: Run 'source venv/bin/activate' then start server")
