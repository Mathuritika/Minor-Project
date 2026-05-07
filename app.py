# app.py
import streamlit as st
import streamlit.components.v1 as components
from retriever import FactRetriever
from predictor import BioBERTPredictor
import time
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Medical Claim Verifier", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize components (Cached so they only load once)
@st.cache_resource
def load_system():
    retriever = FactRetriever()
    predictor = BioBERTPredictor()
    return retriever, predictor

# Header
st.title("🩺 Medical Misinformation Detector (RAG + BioBERT)")
st.markdown("""
This system uses **Retrieval-Augmented Generation (RAG)** and **BioBERT** to verify medical claims.
It searches a database of medical facts and uses AI to determine if a claim is supported, contradicted, or lacks evidence.
""")

# Load system
with st.spinner("Loading AI models and database..."):
    retriever, predictor = load_system()

# Sidebar - System Information
with st.sidebar:
    st.header("⚙️ System Information")
    
    # Device info
    device_info = "🚀 GPU Detected" if predictor.device.type == "cuda" else "💻 Running on CPU"
    st.info(f"**Device:** {device_info}")
    
    # Database info
    st.info(f"**Database:** {retriever.collection.count()} medical documents")
    
    # Settings
    st.header("🔧 Settings")
    st.metric("Similarity Threshold", f"{st.session_state.get('threshold', 0.70)*100:.0f}%")
    st.caption(f"Evidence must be >{st.session_state.get('threshold', 0.70)*100:.0f}% similar to be used")
    
    st.metric("Evidence Retrieved", st.session_state.get('top_k', 3))
    
    st.markdown("---")
    st.caption("💡 GPU significantly speeds up analysis (5-10x faster)")
    
    # Example claims
    st.header("📝 Example Claims")
    st.markdown("""
    **Try these:**
    - Turmeric cures cancer
    - Chemotherapy treats cancer
    - Vitamin C cures COVID-19
    - Radiation therapy is effective
    - Alkaline diet prevents cancer
    """)

# Store threshold in session state
if 'threshold' not in st.session_state:
    st.session_state.threshold = 0.70
if 'top_k' not in st.session_state:
    st.session_state.top_k = 3

# Main Input Area
st.markdown("---")
col_input1, col_input2 = st.columns([3, 1])

with col_input1:
    user_claim = st.text_input(
        "Enter a medical claim to verify:",
        placeholder="e.g., Turmeric cures cancer",
        key="claim_input"
    )

with col_input2:
    st.markdown("<br>", unsafe_allow_html=True)
    verify_button = st.button("🔍 Verify Claim", type="primary", use_container_width=True)

# Process claim
if verify_button and user_claim:
    start_time = time.time()
    
    # Create progress indicators
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Retrieval
        status_text.text("🔍 Searching medical database...")
        progress_bar.progress(20)
        evidence, evidence_scores = retriever.retrieve_evidence(user_claim)
        
        # Step 2: Initial Prediction
        status_text.text("🧠 Running BioBERT model...")
        progress_bar.progress(40)
        
        # Step 3: LIME Analysis
        status_text.text("🔬 Generating explainability analysis... (30-40 seconds)")
        progress_bar.progress(60)
        
        results = predictor.analyze_claim(user_claim, evidence, evidence_scores)
        
        progress_bar.progress(100)
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        # Show processing time
        if processing_time < 45:
            st.success(f"✅ Analysis complete in {processing_time:.1f} seconds")
        else:
            st.warning(f"⏱️ Analysis took {processing_time:.1f} seconds. Consider enabling GPU for faster results.")
        
        st.markdown("---")
        
        # --- DISPLAY DASHBOARD ---
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Prediction with color coding
            prediction = results['label'].upper()
            if prediction == "SUPPORTED":
                st.success(f"### Prediction: {prediction} ✅")
            elif prediction == "CONTRADICTED":
                st.error(f"### Prediction: {prediction} ❌")
            else:
                st.warning(f"### Prediction: {prediction} ⚠️")
            
            # Confidence Scores
            st.markdown("#### Confidence Scores:")
            for label, score in results['confidence'].items():
                # Color code the progress bars
                if label == results['label']:
                    st.progress(score, text=f"**{label}**: {score*100:.1f}%")
                else:
                    st.progress(score, text=f"{label}: {score*100:.1f}%")
            
            st.markdown("---")
            
            # Evidence Quality Warning
            quality = results['evidence_quality']
            if quality == "NO_EVIDENCE":
                st.error("⚠️ **No Relevant Evidence Found**")
                st.caption("Prediction based on claim text only - database contains no information about this topic")
            elif quality == "LOW":
                st.warning("⚠️ **Low Evidence Quality**")
                st.caption(f"Retrieved evidence may not be relevant (avg. similarity: {np.mean(results['evidence_scores'])*100:.1f}%)")
            elif quality == "MEDIUM":
                st.info("ℹ️ **Medium Evidence Quality**")
                st.caption(f"Evidence is somewhat relevant (avg. similarity: {np.mean(results['evidence_scores'])*100:.1f}%)")
            else:
                st.success("✅ **High Evidence Quality**")
                st.caption(f"Strong evidence match (avg. similarity: {np.mean(results['evidence_scores'])*100:.1f}%)")
            
            # Show Retrieved Evidence
            st.markdown("#### Retrieved Evidence from Database:")
            if evidence:
                for i, (fact, score) in enumerate(zip(evidence, evidence_scores)):
                    relevance_pct = score * 100
                    
                    # Color code based on relevance
                    if relevance_pct >= 85:
                        st.success(f"**Evidence {i+1}** (Relevance: {relevance_pct:.1f}% ✅)")
                        st.markdown(f"*{fact}*")
                    elif relevance_pct >= 70:
                        st.info(f"**Evidence {i+1}** (Relevance: {relevance_pct:.1f}% ℹ️)")
                        st.markdown(f"*{fact}*")
                    else:
                        st.warning(f"**Evidence {i+1}** (Relevance: {relevance_pct:.1f}% ⚠️)")
                        st.markdown(f"*{fact}*")
                    
                    if i < len(evidence) - 1:
                        st.markdown("")
            else:
                st.warning("No evidence found in database for this claim.")
                
        with col2:
            st.markdown("### 🧠 Explainable AI (XAI) Analysis")
            st.caption("Detailed word-level analysis showing which terms influenced the prediction")
            
            # Render the explanation HTML
            components.html(results['xai_html'], height=600, scrolling=True)
    
    except Exception as e:
        st.error(f"❌ Error during analysis: {str(e)}")
        st.exception(e)

# Footer with tips
st.markdown("---")
st.markdown("""
### 💡 Tips for Best Results

- **Be specific** in your claims (e.g., "Vitamin D prevents COVID-19" instead of "Vitamins are good")
- The system works best with claims about **specific treatments, medications, or medical interventions**
- **Lower relevance scores** suggest the database may not contain information about this topic
- **Evidence quality matters**: High-quality evidence (>85% similarity) produces more reliable predictions

### 🔍 How It Works

1. **RAG Retrieval**: Searches a database of medical literature for relevant information
2. **BioBERT Classification**: Uses a fine-tuned medical AI model to classify the claim
3. **LIME Explainability**: Shows which words influenced the AI's decision
4. **Smart Fallbacks**: Detects when evidence is too weak and adjusts predictions accordingly
""")

