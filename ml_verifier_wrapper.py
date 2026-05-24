"""
ML Verifier Wrapper - Fixed for proper confidence handling
"""

import sys
from typing import Dict, Any

print("🔄 Loading ML Verifier Wrapper (Fixed Version)...")

# Try to import verdict utils
try:
    from verdict_utils import normalize_verdict, normalize_confidence, create_verification_response
    HAS_VERDICT_UTILS = True
except ImportError:
    HAS_VERDICT_UTILS = False
    print("⚠️ Verdict utils not available, using basic normalization")
    
    def normalize_verdict(v, d='UNVERIFIABLE'):
        if not v: return d
        v_str = str(v).upper()
        if 'TRUE' in v_str or 'REAL' in v_str: return 'TRUE'
        if 'FALSE' in v_str or 'FAKE' in v_str: return 'FALSE'
        return d
    
    def normalize_confidence(c, s="unknown", scale="0-1"):
        try:
            c = float(c) if c is not None else 0.5
            if 0 <= c <= 1:
                return c if scale == "0-1" else c * 100
            return c / 100 if scale == "0-1" else c
        except:
            return 0.5 if scale == "0-1" else 50

try:
    import ml_verifier
    
    # Check if the new get_verdict_from_ml function exists
    if hasattr(ml_verifier, 'get_verdict_from_ml'):
        print("✅ ml_verifier module found with get_verdict_from_ml")
    else:
        print("✅ ml_verifier module found (using predict_fake_news)")
    
    class MLVerifier:
        """Wrapper for ML model with standardized outputs"""
        
        def __init__(self):
            print("✅ ML Verifier initialized")
            self.model_ready = ml_verifier.MODEL_READY
            
            # Use the new function if available, otherwise fallback
            if hasattr(ml_verifier, 'get_verdict_from_ml'):
                self.verify_func = ml_verifier.get_verdict_from_ml
            else:
                self.verify_func = self._legacy_verify
            
            # Test the model
            if self.model_ready:
                try:
                    test_result = self.verify_func("Test claim for verification")
                    print(f"✅ ML model test passed")
                except Exception as e:
                    print(f"⚠️ ML model test failed: {e}")
                    self.model_ready = False
        
        def _legacy_verify(self, text: str) -> Dict[str, Any]:
            """Legacy verification using predict_fake_news"""
            result = ml_verifier.predict_fake_news(text)
            
            if result is None:
                return {
                    "verdict": "UNVERIFIABLE",
                    "confidence": 0.5,
                    "score": 0.5,
                    "is_confident": False,
                    "method": "ml_legacy"
                }
            
            # Parse result
            label = result.get('label', 'UNKNOWN').upper()
            score = result.get('confidence', result.get('score', 0.5))
            
            if label == 'REAL':
                verdict = 'TRUE'
                confidence = score
            elif label == 'FAKE':
                verdict = 'FALSE'
                confidence = score
            else:
                verdict = 'UNVERIFIABLE'
                confidence = 0.5
            
            return {
                "verdict": verdict,
                "confidence": confidence,
                "score": confidence,
                "label": label,
                "is_confident": confidence >= 0.55,
                "method": "ml_legacy",
                "raw_result": result
            }
        
        def verify(self, title: str, summary: str = "") -> Dict[str, Any]:
            """Get prediction from ML model with proper handling"""
            if not self.model_ready:
                return self._get_fallback_result(title)
            
            try:
                # Combine title and summary
                full_text = f"{title}\n\n{summary}" if summary else title
                
                # Get verification result
                result = self.verify_func(full_text)
                
                # Extract values
                verdict = result.get('verdict', 'UNVERIFIABLE')
                confidence = result.get('confidence', 0.5)
                is_confident = result.get('is_confident', False)
                
                # Normalize
                normalized_verdict = normalize_verdict(verdict, 'UNVERIFIABLE')
                normalized_confidence = normalize_confidence(confidence, "ml", "0-1")
                
                # If not confident, mark as unverifiable
                if not is_confident or normalized_confidence < 0.55:
                    normalized_verdict = 'UNVERIFIABLE'
                
                response = {
                    "verdict": normalized_verdict,
                    "confidence": normalized_confidence,
                    "score": normalized_confidence,
                    "is_confident": is_confident,
                    "real_probability": result.get('real_probability', 0.5),
                    "fake_probability": result.get('fake_probability', 0.5),
                    "suspicious_score": result.get('suspicious_score', 0.0),
                    "method": result.get('method', 'ml_bert'),
                    "model": result.get('model', ml_verifier.MODEL_NAME)
                }
                
                # Add explanation based on result
                response['explanation'] = self._generate_explanation(response)
                
                return response
                
            except Exception as e:
                print(f"⚠️ ML prediction error: {e}")
                return self._get_fallback_result(title, str(e))
        
        def _generate_explanation(self, result: Dict) -> str:
            """Generate human-readable explanation"""
            verdict = result['verdict']
            confidence = result['confidence'] * 100
            real_prob = result.get('real_probability', 0.5) * 100
            fake_prob = result.get('fake_probability', 0.5) * 100
            suspicious = result.get('suspicious_score', 0.0) * 100
            
            if not result.get('is_confident', False):
                return f"ML analysis could not make a confident determination (confidence: {confidence:.0f}%). The text may be too short, ambiguous, or contain mixed signals."
            
            if verdict == 'TRUE':
                return f"ML analysis suggests this is likely true (real probability: {real_prob:.0f}%, fake probability: {fake_prob:.0f}%)."
            elif verdict == 'FALSE':
                reason = f"ML analysis indicates this is likely false (fake probability: {fake_prob:.0f}%)."
                if suspicious > 20:
                    reason += f" Found {suspicious:.0f}% suspicious language patterns."
                return reason
            else:
                return f"ML analysis was inconclusive. Real probability: {real_prob:.0f}%, Fake probability: {fake_prob:.0f}%."
        
        def _get_fallback_result(self, title: str, error: str = "") -> Dict[str, Any]:
            """Fallback when ML model fails"""
            # Simple heuristic analysis
            suspicious_words = ["fake", "hoax", "conspiracy", "alien", "miracle", 
                              "secret", "breaking", "shocking", "exposed", "truth"]
            verified_words = ["study", "research", "according", "official", "confirmed", "data"]
            
            title_lower = title.lower()
            
            suspicious_count = sum(1 for word in suspicious_words if word in title_lower)
            verified_count = sum(1 for word in verified_words if word in title_lower)
            
            if suspicious_count > verified_count and suspicious_count >= 2:
                verdict = "FALSE"
                confidence = min(0.7, 0.5 + suspicious_count * 0.1)
            elif verified_count > suspicious_count and verified_count >= 2:
                verdict = "TRUE"
                confidence = min(0.7, 0.5 + verified_count * 0.1)
            else:
                verdict = "UNVERIFIABLE"
                confidence = 0.5
            
            return {
                "verdict": verdict,
                "confidence": confidence,
                "score": confidence,
                "is_confident": confidence >= 0.55,
                "method": "heuristic_fallback",
                "explanation": f"Heuristic analysis found {suspicious_count} suspicious indicators and {verified_count} verification indicators.",
                "error": error if error else None
            }

    ml_verifier_instance = MLVerifier()

except ImportError as e:
    print(f"❌ Could not import ml_verifier: {e}")
    
    class MLVerifier:
        def __init__(self):
            print("⚠️ Using Fallback ML Verifier")
            self.model_ready = False
        
        def verify(self, title: str, summary: str = "") -> Dict[str, Any]:
            # Basic heuristic
            title_lower = title.lower()
            if any(w in title_lower for w in ["fake", "hoax", "conspiracy"]):
                return {"verdict": "FALSE", "confidence": 0.6, "score": 0.6, 
                       "is_confident": True, "method": "heuristic", 
                       "explanation": "Contains suspicious keywords."}
            elif any(w in title_lower for w in ["study", "research", "according"]):
                return {"verdict": "TRUE", "confidence": 0.6, "score": 0.6,
                       "is_confident": True, "method": "heuristic",
                       "explanation": "Contains verification indicators."}
            else:
                return {"verdict": "UNVERIFIABLE", "confidence": 0.5, "score": 0.5,
                       "is_confident": False, "method": "heuristic",
                       "explanation": "Insufficient information for analysis."}
    
    ml_verifier_instance = MLVerifier()


def get_ml_verifier():
    return ml_verifier_instance


if __name__ == "__main__":
    print("\n🧪 Testing ML Verifier (Fixed)")
    print("="*60)
    
    verifier = get_ml_verifier()
    
    test_cases = [
        ("Scientists confirm climate change is accelerating", "Real news"),
        ("BREAKING: Aliens found in New York!!! Government hiding TRUTH!!!", "Fake news"),
        ("COVID vaccines contain microchips for tracking", "Fake news"),
    ]
    
    for claim, expected in test_cases:
        print(f"\n📝 Testing: {claim[:50]}...")
        print(f"   Expected: {expected}")
        result = verifier.verify(claim)
        print(f"   Verdict: {result['verdict']}")
        print(f"   Confidence: {result['confidence']*100:.0f}%")
        print(f"   Is Confident: {result.get('is_confident', False)}")
        print(f"   Explanation: {result.get('explanation', 'N/A')}")