# config.py

# Chroma Database Path (Point this to the folder you downloaded)
CHROMA_DB_DIR = "./chroma_db"

# The name of the collection inside your Chroma DB 
COLLECTION_NAME = "cancer_facts" 

# Models
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2" 
BIOBERT_MODEL_PATH = "./biobert_final_model" 

# RAG Retrieval Settings
TOP_K_EVIDENCE = 3  # Retrieve top 3 pieces of evidence
SIMILARITY_THRESHOLD = 0.80  # Minimum 70% similarity to accept evidence

# LIME Performance Settings (OPTIMIZED for 30-40 second results)
LIME_NUM_SAMPLES = 500  # Sweet spot: detailed results in ~30-40 seconds
LIME_NUM_FEATURES = 15  # Show top 15 influential words
LIME_BATCH_SIZE = 32  # Process 32 samples at once

# Model Settings
MAX_LENGTH = 256  # Reduced from 512 for speed (still maintains accuracy)
USE_GPU = True  # Auto-detects, set to False to force CPU