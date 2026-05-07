# predictor.py
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer
import config
import numpy as np

class BioBERTPredictor:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(config.BIOBERT_MODEL_PATH)
        self.model = AutoModelForSequenceClassification.from_pretrained(config.BIOBERT_MODEL_PATH)
        self.model.eval()
        
        # Move model to GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        print(f"🚀 Model loaded on: {self.device}")
        
        self.labels = ["supported", "contradicted", "insufficient_evidence"]
        
        # Optimized LIME settings
        self.explainer = LimeTextExplainer(
            class_names=self.labels,
            bow=False,  # Use word order (better for BERT)
            split_expression=r'\W+',
        )

    @torch.no_grad()
    def predict_pipeline(self, text_list):
        """Optimized batch prediction for LIME."""
        batch_size = config.LIME_BATCH_SIZE
        all_probs = []
        
        for i in range(0, len(text_list), batch_size):
            batch = text_list[i:i+batch_size]
            inputs = self.tokenizer(
                batch, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=config.MAX_LENGTH
            ).to(self.device)
            
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=1)
            all_probs.append(probs.cpu().numpy())
        
        return np.vstack(all_probs)

    def analyze_claim(self, claim, evidence_list, evidence_scores=None):
        """
        Analyze a claim with retrieved evidence.
        Implements smart fallback for missing or weak evidence.
        """
        # CASE 1: No evidence found at all
        if not evidence_list or len(evidence_list) == 0:
            return self._no_evidence_response(claim)
        
        # CASE 2: Evidence exists but is weak/irrelevant
        avg_score = np.mean(evidence_scores) if evidence_scores else 0.0
        
        if avg_score < 0.70:
            # Evidence is too generic - be transparent about it
            return self._weak_evidence_response(claim, evidence_list, evidence_scores)
        
        # CASE 3: Good evidence - proceed with full analysis
        # 1. Combine Claim and Evidence
        combined_text = f"Claim: {claim}\nEvidence: " + " ".join(evidence_list)
        
        # 2. Get Prediction and Confidence Scores
        probs = self.predict_pipeline([combined_text])[0]
        predicted_class_idx = np.argmax(probs)
        predicted_label = self.labels[predicted_class_idx]
        
        # 3. Generate LIME explanation (optimized)
        explanation = self.explainer.explain_instance(
            combined_text, 
            self.predict_pipeline,
            num_features=config.LIME_NUM_FEATURES,
            num_samples=config.LIME_NUM_SAMPLES,
            top_labels=1,
        )
        
        # 4. Determine evidence quality
        if avg_score >= 0.85:
            quality = "HIGH"
        elif avg_score >= 0.70:
            quality = "MEDIUM"
        else:
            quality = "LOW"
        
        # 5. Enhanced HTML with custom styling
        xai_html = self._enhance_lime_html(explanation, predicted_label, probs, quality, avg_score)
        
        return {
            "label": predicted_label,
            "confidence": {label: float(prob) for label, prob in zip(self.labels, probs)},
            "combined_text": combined_text,
            "xai_html": xai_html,
            "evidence_quality": quality,
            "evidence_scores": evidence_scores if evidence_scores else []
        }
    
    def _no_evidence_response(self, claim):
        """Handle cases where no evidence is found."""
        html = f"""
        <div style="background-color: #f8d7da; border-left: 4px solid #dc3545; 
                    padding: 20px; border-radius: 5px;">
            <h4 style="margin-top: 0; color: #721c24;">❌ No Evidence Found</h4>
            <p style="color: #721c24; margin-bottom: 10px;">
                <strong>Claim:</strong> {claim}
            </p>
            <p style="color: #721c24; font-size: 14px; margin: 10px 0;">
                The database does not contain any medical literature relevant to this claim.
            </p>
            <div style="background-color: white; padding: 12px; border-radius: 3px; margin-top: 10px;">
                <p style="margin: 0; font-size: 13px; color: #666;">
                    <strong>⚠️ What this means:</strong><br>
                    • No documents matched your query above the similarity threshold ({config.SIMILARITY_THRESHOLD*100:.0f}%)<br>
                    • The prediction defaults to <strong>INSUFFICIENT_EVIDENCE</strong><br>
                    • Consider expanding the database or lowering the similarity threshold
                </p>
            </div>
        </div>
        """
        
        return {
            "label": "insufficient_evidence",
            "confidence": {
                "supported": 0.0,
                "contradicted": 0.0,
                "insufficient_evidence": 1.0
            },
            "combined_text": f"Claim: {claim}\nEvidence: No relevant evidence found in database.",
            "xai_html": html,
            "evidence_quality": "NO_EVIDENCE",
            "evidence_scores": []
        }
    
    def _weak_evidence_response(self, claim, evidence_list, evidence_scores):
        """Handle cases where evidence exists but isn't relevant enough."""
        avg_score = np.mean(evidence_scores) if evidence_scores else 0.0
        
        html = f"""
        <div style="background-color: #fff3cd; border-left: 4px solid #ffc107; 
                    padding: 20px; border-radius: 5px;">
            <h4 style="margin-top: 0; color: #856404;">⚠️ Weak Evidence Quality</h4>
            <p style="color: #856404; margin-bottom: 10px;">
                <strong>Claim:</strong> {claim}
            </p>
            <p style="color: #856404; margin-bottom: 10px;">
                <strong>Issue:</strong> Retrieved evidence is too generic or not specific to this claim.
            </p>
            <p style="color: #856404; margin-bottom: 10px;">
                <strong>Average Relevance:</strong> {avg_score*100:.1f}% 
                (Required: {config.SIMILARITY_THRESHOLD*100:.0f}%)
            </p>
            <div style="background-color: white; padding: 12px; border-radius: 3px; margin-top: 10px;">
                <p style="margin: 0 0 8px 0; font-size: 13px; color: #666;">
                    <strong>Best match found:</strong>
                </p>
                <p style="margin: 0; font-size: 13px; color: #495057; font-style: italic;">
                    "{evidence_list[0] if evidence_list else 'None'}"
                </p>
                <p style="margin: 8px 0 0 0; font-size: 12px; color: #999;">
                    Relevance: {evidence_scores[0]*100:.1f}%
                </p>
            </div>
            <div style="background-color: #fff; padding: 12px; border-radius: 3px; margin-top: 10px; border: 1px solid #ffc107;">
                <p style="margin: 0; font-size: 13px; color: #856404;">
                    <strong>🔍 Diagnosis:</strong><br>
                    The database lacks specific information about this topic. The retrieved evidence is 
                    general information about cancer, not specific to the claim being verified.
                    <br><br>
                    <strong>📋 Recommendation:</strong><br>
                    • Add more specific documents about this topic to the database<br>
                    • Or accept that this claim cannot be verified with current data<br>
                    • Prediction defaulted to <strong>INSUFFICIENT_EVIDENCE</strong>
                </p>
            </div>
        </div>
        """
        
        return {
            "label": "insufficient_evidence",
            "confidence": {
                "supported": 0.0,
                "contradicted": 0.0,
                "insufficient_evidence": 1.0
            },
            "combined_text": f"Claim: {claim}\nEvidence: Generic information found, not claim-specific.",
            "xai_html": html,
            "evidence_quality": "LOW",
            "evidence_scores": evidence_scores
        }
    
    def _enhance_lime_html(self, explanation, predicted_label, probs, quality, avg_score):
        """Create enhanced HTML with better styling and info."""
        base_html = explanation.as_html()
        
        # Quality color coding
        quality_colors = {
            "HIGH": "#28a745",
            "MEDIUM": "#17a2b8",
            "LOW": "#ffc107"
        }
        quality_color = quality_colors.get(quality, "#6c757d")
        
        # Add header with prediction info
        header = f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    color: white; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
            <h3 style="margin: 0; color: white;">🔬 Word-Level Explainability Analysis</h3>
            <p style="margin: 5px 0 0 0; font-size: 14px; opacity: 0.9;">
                Prediction: <strong>{predicted_label.upper()}</strong> 
                (Confidence: {probs[np.argmax(probs)]*100:.1f}%)
            </p>
            <p style="margin: 5px 0 0 0; font-size: 13px; opacity: 0.85;">
                Evidence Quality: <span style="background-color: {quality_color}; padding: 2px 8px; border-radius: 3px; font-weight: bold;">{quality}</span>
                ({avg_score*100:.1f}% average relevance)
            </p>
        </div>
        <div style="background-color: #f8f9fa; padding: 12px; border-radius: 5px; margin-bottom: 10px;">
            <p style="margin: 0; font-size: 13px; color: #495057;">
                <strong>📊 How to read this analysis:</strong><br>
                <span style="background-color: #90EE90; padding: 2px 6px; border-radius: 3px; margin: 2px;">Green words</span> 
                support the <strong>{predicted_label}</strong> prediction<br>
                <span style="background-color: #FFB6C6; padding: 2px 6px; border-radius: 3px; margin: 2px;">Pink/Red words</span> 
                contradict the prediction<br>
                <strong>Color intensity</strong> shows the strength of influence on the model's decision
            </p>
        </div>
        """
        
        return header + base_html