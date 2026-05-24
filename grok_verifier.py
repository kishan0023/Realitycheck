"""
xAI Grok API Integration
"""
import os
import json
from typing import Dict, Any, Optional
import requests
from datetime import datetime

class GrokVerifier:
    """xAI Grok API client for fact-checking"""
    
    def __init__(self, api_key: str = None, api_url: str = None):
        self.api_key = api_key or os.getenv("GROK_API_KEY")
        self.api_url = api_url or os.getenv("GROK_API_URL", "https://api.x.ai/v1/chat/completions")
        self.model = "grok-beta"  # Adjust based on available models
        
        # Fallback to Groq if Grok is not available
        self.use_groq_fallback = True
        self.groq_client = None
        
        if not self.api_key:
            print("⚠️ Grok API key not found")
            if self.use_groq_fallback:
                try:
                    from enhanced_groq_verifier_fixed import EnhancedGroqVerifier
                    self.groq_client = EnhancedGroqVerifier()
                    print("✅ Using Groq as fallback for Grok")
                except:
                    print("❌ No fallback available")
    
    def verify(self, claim: str, context: str = "", 
               evidence: list = None) -> Dict[str, Any]:
        """
        Verify claim using Grok
        
        Args:
            claim: Claim to verify
            context: Additional context
            evidence: List of evidence from RAG
        
        Returns:
            Verification result dict
        """
        # If no Grok API key, use fallback
        if not self.api_key and self.groq_client:
            return self.groq_client.verify_with_cot(claim, context, evidence)
        
        # Prepare evidence text
        evidence_text = ""
        if evidence:
            evidence_text = "\n".join([
                f"Evidence {i+1}: {e.get('text', '')[:200]}..."
                for i, e in enumerate(evidence[:3])
            ])
        
        # Prepare messages for Grok
        messages = [
            {
                "role": "system",
                "content": """You are a fact-checking assistant. Analyze claims and provide:
                1. Verdict: TRUE, FALSE, MIXED, or UNVERIFIABLE
                2. Confidence: 0-100%
                3. Step-by-step reasoning
                4. Key evidence points
                5. Potential biases detected
                
                Consider: logical consistency, evidence quality, source credibility, and common fake news patterns."""
            },
            {
                "role": "user",
                "content": f"""Claim: {claim}
                
                Context: {context}
                
                Available Evidence:
                {evidence_text}
                
                Please analyze this claim step by step and provide your fact-check assessment."""
            }
        ]
        
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.1,  # Low temperature for factual analysis
                "max_tokens": 1000
            }
            
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            grok_response = result["choices"][0]["message"]["content"]
            
            # Parse the response
            return self._parse_grok_response(grok_response)
            
        except Exception as e:
            print(f"⚠️ Grok API error: {e}")
            # Fallback to Groq if available
            if self.groq_client:
                return self.groq_client.verify_with_cot(claim, context, evidence)
            return self._get_default_response()
    
    def _parse_grok_response(self, response_text: str) -> Dict[str, Any]:
        """
        Parse Grok's response into structured format
        
        Args:
            response_text: Raw response from Grok
        
        Returns:
            Structured result dict
        """
        # Extract verdict using keywords
        verdict_map = {
            "TRUE": ["true", "accurate", "correct", "verified", "factual"],
            "FALSE": ["false", "inaccurate", "incorrect", "debunked", "fake"],
            "MIXED": ["mixed", "partially", "somewhat", "partly"],
            "UNVERIFIABLE": ["unverifiable", "cannot verify", "insufficient"]
        }
        
        text_lower = response_text.lower()
        verdict = "UNVERIFIABLE"
        confidence = 50
        
        # Determine verdict
        for v, keywords in verdict_map.items():
            for keyword in keywords:
                if keyword in text_lower:
                    verdict = v
                    break
            if verdict != "UNVERIFIABLE":
                break
        
        # Extract confidence (look for percentages)
        import re
        percentages = re.findall(r'(\d+)%', response_text)
        if percentages:
            confidence = min(100, max(0, int(percentages[0])))
        else:
            # Estimate confidence based on language
            confidence_words = {
                "certainly": 95, "definitely": 90, "clearly": 85,
                "likely": 75, "probably": 70, "possibly": 60,
                "uncertain": 40, "doubtful": 30, "unlikely": 20
            }
            for word, conf in confidence_words.items():
                if word in text_lower:
                    confidence = conf
                    break
        
        return {
            "verdict": verdict,
            "confidence": confidence,
            "reasoning": response_text,
            "source": "grok",
            "timestamp": datetime.now().isoformat(),
            "parsed_successfully": True
        }
    
    def _get_default_response(self) -> Dict[str, Any]:
        """Return default response when API fails"""
        return {
            "verdict": "UNVERIFIABLE",
            "confidence": 0,
            "reasoning": "Unable to analyze claim due to API error.",
            "source": "grok",
            "timestamp": datetime.now().isoformat(),
            "parsed_successfully": False
        }
    
    def batch_verify(self, claims: list) -> list:
        """Verify multiple claims (efficient batch processing)"""
        results = []
        for claim in claims:
            results.append(self.verify(claim))
        return results

# Singleton instance
_grok_instance = None

def get_grok_verifier():
    global _grok_instance
    if _grok_instance is None:
        _grok_instance = GrokVerifier()
    return _grok_instance