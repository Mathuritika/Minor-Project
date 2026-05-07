# add_supplement_facts.py
import chromadb
from sentence_transformers import SentenceTransformer

# Connect to existing database
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="cancer_facts")

# Facts about supplements and alternative treatments
SUPPLEMENT_FACTS = [
    # Turmeric/Curcumin - SPECIFIC FACTS
    "Curcumin is the active compound in turmeric that has been studied for potential anti-inflammatory effects.",
    "Laboratory studies show curcumin may have anti-cancer properties in test tubes and animal models, but human clinical evidence is limited.",
    "Curcumin has very poor bioavailability when taken orally, meaning most of it is not absorbed by the body.",
    "There is no conclusive clinical evidence that turmeric or curcumin can cure cancer in humans.",
    "Some studies suggest curcumin may enhance the effects of conventional cancer treatments, but should only be used under medical supervision.",
    "Curcumin supplements may interact with chemotherapy drugs and blood thinners.",
    "Multiple clinical trials on curcumin for cancer treatment have shown it cannot cure cancer as a standalone treatment.",
    "The American Cancer Society states there is no reliable scientific evidence that turmeric or curcumin can prevent or cure cancer.",
    "Turmeric shows promise in laboratory research, but translating these findings to human cancer treatment has been unsuccessful.",
    "High doses of curcumin supplements can cause gastrointestinal side effects and may interfere with cancer medications.",
    
    # Vitamin C
    "High-dose vitamin C has been studied as a potential cancer treatment, but results have been mixed and inconclusive.",
    "There is insufficient evidence to support vitamin C as a standalone cancer cure.",
    "Intravenous vitamin C shows different effects than oral supplements, but clinical evidence for cancer treatment remains limited.",
    "The FDA has not approved vitamin C as a cancer treatment due to lack of conclusive evidence.",
    "Some studies suggest high-dose IV vitamin C may help reduce chemotherapy side effects, but cannot replace standard treatment.",
    
    # Green Tea
    "Green tea contains polyphenols that have shown anti-cancer properties in laboratory studies.",
    "Clinical evidence for green tea preventing or curing cancer in humans is limited and inconclusive.",
    "Green tea extracts in high doses can cause liver damage and should not be used as cancer treatment without medical supervision.",
    
    # Cannabis/CBD
    "Some studies suggest cannabinoids may help with cancer-related symptoms like pain and nausea, but do not cure cancer.",
    "There is no scientific evidence that cannabis or CBD oil can cure cancer.",
    "The FDA has not approved cannabis or CBD as a cancer treatment, only for symptom management in some cases.",
    
    # Essiac Tea
    "Essiac tea is an herbal mixture that has been marketed as a cancer cure, but has no proven anti-cancer effects in human clinical trials.",
    "Multiple studies have found no evidence that Essiac tea can treat or prevent cancer.",
    
    # Alkaline Diet
    "Alkaline diets have not been proven to prevent or cure cancer in scientific studies.",
    "The body tightly regulates blood pH regardless of diet, and cancer cells can survive in various pH environments.",
    "There is no credible scientific evidence supporting alkaline water or diets as cancer treatments.",
    
    # Laetrile/Amygdalin
    "Laetrile (amygdalin from apricot kernels) has been proven ineffective and potentially toxic for cancer treatment.",
    "The FDA banned laetrile due to lack of effectiveness and risk of cyanide poisoning.",
    "Multiple clinical trials have shown laetrile provides no benefit for cancer patients and can be harmful.",
    
    # Shark Cartilage
    "Shark cartilage supplements have been studied and found ineffective for cancer treatment.",
    "Large-scale clinical trials found no evidence that shark cartilage can slow cancer growth or improve survival.",
    
    # Gerson Therapy
    "Gerson therapy, involving coffee enemas and special diets, has no proven effectiveness against cancer and can be dangerous.",
    "There is no scientific evidence supporting Gerson therapy as a cancer treatment.",
    
    # Oxygen Therapy
    "Hyperbaric oxygen therapy and ozone therapy have not been proven effective for cancer treatment.",
    "The theory that cancer cannot survive in oxygen-rich environments is not supported by scientific evidence.",
    
    # General Context - IMPORTANT
    "Many substances show anti-cancer effects in laboratory tests but fail to work in human trials due to bioavailability, dosing, and complexity of cancer.",
    "The FDA has not approved turmeric, curcumin, or most herbal supplements as cancer treatments.",
    "Complementary therapies should never replace conventional cancer treatment without medical consultation.",
    "Clinical trials in humans are necessary to establish treatment safety and efficacy.",
    "Laboratory and animal study results do not directly translate to human cancer treatment effectiveness.",
    "Alternative treatments marketed as cancer cures often prey on desperate patients and can delay effective treatment.",
    "Delaying or refusing proven cancer treatments in favor of unproven alternatives significantly reduces survival rates.",
    "The National Cancer Institute maintains a database of complementary and alternative medicine approaches, noting which lack scientific evidence.",
    
    # Evidence-based treatments for context
    "Surgery, chemotherapy, radiation therapy, immunotherapy, and targeted therapy are evidence-based cancer treatments approved by medical authorities.",
    "Cancer treatment should be individualized based on cancer type, stage, and patient factors, determined by qualified oncologists.",
    "Clinical trials provide the highest level of evidence for determining cancer treatment effectiveness.",
    "Peer-reviewed scientific studies are necessary to validate any cancer treatment claims.",
]

# Get current count
current_count = collection.count()
print(f"📊 Current documents in database: {current_count}")
print(f"➕ Adding {len(SUPPLEMENT_FACTS)} new facts about alternative treatments...")

# Add new documents
new_ids = [f"doc_supplement_{i}" for i in range(len(SUPPLEMENT_FACTS))]

try:
    collection.add(
        documents=SUPPLEMENT_FACTS,
        ids=new_ids
    )
    print(f"✅ Successfully added {len(SUPPLEMENT_FACTS)} new facts!")
    print(f"📊 Total documents now: {collection.count()}")
except Exception as e:
    print(f"❌ Error adding documents: {e}")
    exit(1)

print("\n" + "="*80)
print("🔍 TESTING NEW DATABASE WITH IMPROVED CONTENT")
print("="*80)

# Test the improvement with multiple queries
test_queries = [
    "turmeric cures cancer",
    "curcumin cancer treatment",
    "vitamin C cancer cure",
    "alkaline diet prevents cancer"
]

for query in test_queries:
    print(f"\n📝 Query: '{query}'")
    print("-" * 80)
    
    test_results = collection.query(
        query_texts=[query],
        n_results=3
    )
    
    for i, (doc, dist) in enumerate(zip(test_results['documents'][0], test_results['distances'][0])):
        similarity = 1 / (1 + dist)
        print(f"\n{i+1}. Similarity: {similarity:.3f} ({similarity*100:.1f}%)")
        print(f"   {doc[:200]}...")

print("\n" + "="*80)
print("✅ DATABASE UPDATE COMPLETE!")
print("="*80)
print("\n💡 Next steps:")
print("1. The database now contains information about alternative treatments")
print("2. Run your Streamlit app: streamlit run app.py")
print("3. Test with: 'Turmeric cures cancer' - should now get relevant evidence")