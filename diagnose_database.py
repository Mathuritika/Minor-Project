# diagnose_database.py
import chromadb
import config

client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
collection = client.get_collection(name=config.COLLECTION_NAME)

# Test queries
test_claims = [
    "turmeric cures cancer",
    "turmeric cancer treatment",
    "curcumin cancer",
    "chemotherapy effective",
    "radiation therapy cancer"
]

print("=" * 80)
print("DATABASE DIAGNOSTIC REPORT")
print("=" * 80)

# Get total documents
total_docs = collection.count()
print(f"\n📊 Total documents in database: {total_docs}")

# Test each query
for claim in test_claims:
    print(f"\n{'='*80}")
    print(f"🔍 Query: '{claim}'")
    print(f"{'='*80}")
    
    results = collection.query(
        query_texts=[claim],
        n_results=5
    )
    
    docs = results['documents'][0]
    distances = results['distances'][0]
    
    if docs:
        for i, (doc, dist) in enumerate(zip(docs, distances)):
            similarity = 1 / (1 + dist)
            print(f"\n{i+1}. Similarity: {similarity:.3f} (Distance: {dist:.3f})")
            print(f"   Text: {doc[:200]}...")
    else:
        print("   ❌ No results found!")

print("\n" + "=" * 80)