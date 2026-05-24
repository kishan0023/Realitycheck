# enhanced_scoring.py
"""
Enhanced Fake News Scoring System with Adaptive Weights
NO RAG VERSION - Removed RAG component
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime
import json
import re
import logging
from dataclasses import dataclass
from enum import Enum

# Import centralized normalizer
from verdict_utils import (
    normalize_verdict, normalize_confidence, 
    verdict_to_category, get_display_label,
    CONFIDENCE_THRESHOLDS
)

# Set up logging
logger = logging.getLogger(__name__)

class VerdictType(Enum):
    """Standardized verdict types"""
    TRUE = "TRUE"
    LIKELY_TRUE = "LIKELY_TRUE"
    PROBABLY_TRUE = "PROBABLY_TRUE"
    UNCERTAIN = "UNCERTAIN"
    UNVERIFIED = "UNVERIFIED"
    SUSPICIOUS = "SUSPICIOUS"
    PROBABLY_FALSE = "PROBABLY_FALSE"
    LIKELY_FALSE = "LIKELY_FALSE"
    FALSE = "FALSE"
    MIXED = "MIXED"

@dataclass
class ComponentScores:
    """Structured component scores (all 0-1 scale) - NO RAG"""
    ml: float
    groq: Optional[float] = None
    grok: Optional[float] = None
    factcheck: Optional[float] = None
    heuristics: float = 0.5
    llm_source: str = "groq"  # 'groq' or 'grok'

class EnhancedScoringSystem:
    """
    Enhanced scoring system with adaptive weights
    Supports: ML, Groq, Grok, Google FactCheck, Heuristics
    All internal calculations use 0-1 scale
    NO RAG COMPONENT
    """
    
    def __init__(self, config: Optional[Dict] = None):
        logger.info("Initializing Enhanced Scoring System (No RAG)...")
        
        # Configuration with defaults
        self.config = config or self._get_default_config()
        
        # Compiled regex patterns for efficiency
        self.absurd_pattern = re.compile(
            r'\b(aliens?|ufo|extraterrestrial|miracle cure|100% effective|time travel|flat earth|world ending)\b',
            re.IGNORECASE
        )
        
        self.verification_pattern = re.compile(
            r'\b(according to|official statement|confirmed by|study shows|research indicates|data suggests)\b',
            re.IGNORECASE
        )
        
        logger.info("Enhanced Scoring System initialized (No RAG)")
    
    def _get_default_config(self) -> Dict:
        """Get default configuration - NO RAG weights"""
        return {
            # Base weights (NO RAG)
            "base_weights": {
                "ml": 0.30,
                "llm": 0.35,  # Groq or Grok
                "factcheck": 0.25,
                "heuristics": 0.10
            },
            
            # Verdict to probability mapping (0-1 scale)
            "verdict_mapping": {
                "TRUE": 0.95,
                "LIKELY_TRUE": 0.85,
                "PROBABLY_TRUE": 0.70,
                "UNCERTAIN": 0.50,
                "UNVERIFIED": 0.50,
                "UNVERIFIABLE": 0.50,
                "SUSPICIOUS": 0.40,
                "MIXED": 0.50,
                "PROBABLY_FALSE": 0.30,
                "LIKELY_FALSE": 0.15,
                "FALSE": 0.05,
                "MISLEADING": 0.10,
            },
            
            # Source credibility
            "source_credibility": {
                'reuters.com': 0.95, 'apnews.com': 0.95, 'bbc.com': 0.90,
                'thehindu.com': 0.85, 'ndtv.com': 0.82, 'news18.com': 0.80,
                'altnews.in': 0.78, 'boomlive.in': 0.77, 'factly.in': 0.76,
                'vishvasnews.com': 0.75,
                'timesofindia.indiatimes.com': 0.68,
                'indianexpress.com': 0.72
            },
            
            # Thresholds (0-1 scale)
            "thresholds": {
                "high_confidence": 0.8,
                "low_confidence": 0.3,
                "final_verdict": {
                    "true": 0.7,
                    "false": 0.3,
                    "mixed": (0.4, 0.6)
                }
            },
            
            # Heuristics penalties
            "penalties": {
                "fake_keywords": 0.3,
                "sensational_words": 0.2,
                "clickbait": 0.2,
                "absurd_claims": 0.4,
                "verification_bonus": 0.05
            }
        }
    
    def calculate_final_score(self,
                         ml_result: Dict,
                         llm_result: Dict,
                         factcheck_result: Optional[Dict] = None,
                         text_indicators: Dict = None) -> Dict[str, Any]:
        """
        Calculate final verdict using all available components (NO RAG)
        
        Args:
            ml_result: Dict with 'label' (FAKE/REAL) and 'score' (0-1)
            llm_result: Dict with 'verdict' and 'confidence' (0-100 or 0-1)
            factcheck_result: Optional dict from Google FactCheck API
            text_indicators: Dict from text analysis
        
        Returns:
            Complete analysis result with standardized verdict and 0-100% confidence
        """
        logger.info("Starting enhanced scoring analysis (No RAG)")
        
        # Initialize defaults
        text_indicators = text_indicators or {}
        
        # Extract component scores (all 0-1 scale)
        component_scores = self._extract_component_scores(
            ml_result, llm_result, factcheck_result
        )
        
        # Calculate adaptive weights
        weights = self._calculate_adaptive_weights(
            ml_confidence=component_scores.ml,
            llm_confidence=component_scores.groq or component_scores.grok or 0.5,
            factcheck_result=factcheck_result,
            text_indicators=text_indicators
        )
        
        # Calculate heuristics score
        heuristics_score = self._calculate_heuristics_score(text_indicators)
        component_scores.heuristics = heuristics_score
        
        # Apply calibration
        calibrated_scores = self._calibrate_scores(component_scores, weights)
        
        # Calculate weighted final score (0-1)
        final_score = self._calculate_weighted_score(calibrated_scores, weights, heuristics_score)
        
        # Determine verdict (returns standardized verdict)
        verdict, confidence_01 = self._determine_verdict(final_score)
        
        # Convert confidence to 0-100 for output
        confidence_100 = confidence_01 * 100
        
        # Generate explanation
        explanation = self._generate_explanation(
            calibrated_scores, weights, final_score, verdict
        )
        
        # Build response
        result = self._build_result(
            final_score, verdict, confidence_100, calibrated_scores,
            weights, explanation, component_scores.llm_source
        )
        
        logger.info(f"Final verdict: {verdict} (confidence: {confidence_100:.1f}%, score: {final_score:.3f})")
        
        return result
    
    def _extract_component_scores(self, ml_result: Dict, llm_result: Dict,
                            factcheck_result: Optional[Dict]) -> ComponentScores:
        """Extract scores from all components - ALL in 0-1 scale"""
        
        # ML score (ensure 0-1)
        ml_score = ml_result.get('score', 0.5)
        ml_score = normalize_confidence(ml_score, "ml", "0-1")
        
        ml_label = ml_result.get('label', 'UNCERTAIN').upper()
        ml_normalized_label = normalize_verdict(ml_label, 'UNVERIFIABLE')
        
        # Map to probability
        verdict_mapping = self.config["verdict_mapping"]
        ml_probability = verdict_mapping.get(ml_normalized_label, 0.5)
        
        # Combine label probability with score confidence
        ml_final = (ml_probability * ml_score) + (0.5 * (1 - ml_score))
        
        # LLM score
        llm_verdict = llm_result.get('verdict', 'UNVERIFIABLE')
        llm_normalized_verdict = normalize_verdict(llm_verdict, 'UNVERIFIABLE')
        
        llm_raw_confidence = llm_result.get('confidence', 50)
        llm_confidence_01 = normalize_confidence(llm_raw_confidence, "llm", "0-1")
        
        # Map verdict to probability
        llm_probability = verdict_mapping.get(llm_normalized_verdict, 0.5)
        
        # Combine verdict probability with confidence
        llm_final = (llm_probability * llm_confidence_01) + (0.5 * (1 - llm_confidence_01))
        
        # FactCheck score (already 0-1 in google_factcheck.py)
        factcheck_score = 0.5
        if isinstance(factcheck_result, dict) and factcheck_result.get('has_factcheck'):
            factcheck_score = factcheck_result.get('average_rating', 0.5)
            factcheck_score = normalize_confidence(factcheck_score, "factcheck", "0-1")
        
        # Determine LLM source
        llm_source = llm_result.get('source', 'groq')
        
        return ComponentScores(
            ml=ml_final,
            groq=llm_final if llm_source == 'groq' else None,
            grok=llm_final if llm_source == 'grok' else None,
            factcheck=factcheck_score,
            llm_source=llm_source
        )
    
    def _calculate_adaptive_weights(self, ml_confidence: float, llm_confidence: float,
                                  factcheck_result: Optional[Dict],
                                  text_indicators: Dict) -> Dict[str, float]:
        """Calculate dynamic weights based on confidence and context (NO RAG)"""
        weights = self.config["base_weights"].copy()
        thresholds = self.config["thresholds"]
        
        # Adjust based on ML confidence
        if ml_confidence > thresholds["high_confidence"]:
            weights["ml"] += 0.15
            weights["llm"] -= 0.10
        elif ml_confidence < thresholds["low_confidence"]:
            weights["ml"] -= 0.10
            weights["llm"] += 0.10
        
        # Adjust based on factcheck availability
        if factcheck_result and factcheck_result.get('has_factcheck'):
            count = factcheck_result.get('count', 0)
            if count >= 3:
                weights["factcheck"] += 0.15
                weights["ml"] -= 0.08
                weights["llm"] -= 0.07
        
        # Adjust based on text heuristics
        if text_indicators.get('has_clickbait') or text_indicators.get('has_sensational_words'):
            weights["heuristics"] += 0.10
        
        # Normalize weights
        total = sum(weights.values())
        if total > 0:
            normalized_weights = {k: v/total for k, v in weights.items()}
        else:
            normalized_weights = weights
        
        return normalized_weights
    
    def _get_source_credibility(self, source_url: str) -> float:
        """Get credibility score for a source URL"""
        if not source_url:
            return 0.5
        
        try:
            domain_match = re.search(r'https?://(?:www\.)?([^/]+)', source_url.lower())
            if domain_match:
                domain = domain_match.group(1)
                credibility_map = self.config["source_credibility"]
                
                if domain in credibility_map:
                    return credibility_map[domain]
                
                for known_domain, credibility in credibility_map.items():
                    if known_domain in domain:
                        return credibility
        except Exception as e:
            logger.warning(f"Error extracting domain: {e}")
        
        return 0.5
    
    def _calculate_heuristics_score(self, text_indicators: Dict) -> float:
        """Calculate heuristics score"""
        score = 0.5
        penalties = self.config["penalties"]
        
        # Apply penalties
        if text_indicators.get('has_fake_keywords'):
            score -= penalties["fake_keywords"]
        if text_indicators.get('has_sensational_words'):
            score -= penalties["sensational_words"]
        if text_indicators.get('has_clickbait'):
            score -= penalties["clickbait"]
        
        # Check for absurd claims
        text = text_indicators.get('text', '')
        if self.absurd_pattern.search(text):
            score -= penalties["absurd_claims"]
        
        # Check for verification indicators
        verification_matches = len(self.verification_pattern.findall(text))
        if verification_matches > 0:
            score += min(0.2, verification_matches * penalties["verification_bonus"])
        
        return max(0, min(1, score))
    
    def _calibrate_scores(self, scores: ComponentScores, weights: Dict) -> ComponentScores:
        """Apply calibration to component scores"""
        # Sigmoid calibration for ML
        ml_calibrated = 1 / (1 + np.exp(-(scores.ml - 0.5) * 3))
        
        # LLM calibration
        llm_score = scores.grok if scores.llm_source == 'grok' else scores.groq
        if llm_score is not None:
            if scores.llm_source == 'grok':
                llm_calibrated = min(1.0, llm_score * 1.1)
            else:
                llm_calibrated = llm_score
        else:
            llm_calibrated = 0.5
        
        return ComponentScores(
            ml=ml_calibrated,
            groq=llm_calibrated if scores.llm_source == 'groq' else None,
            grok=llm_calibrated if scores.llm_source == 'grok' else None,
            factcheck=scores.factcheck,
            llm_source=scores.llm_source
        )
    
    def _calculate_weighted_score(self, scores: ComponentScores, 
                            weights: Dict, heuristics_score: float) -> float:
        """Calculate weighted final score (0-1 scale) - NO RAG"""
        weighted_sum = 0.0
        
        # ML contribution
        weighted_sum += weights.get('ml', 0) * scores.ml
        
        # LLM contribution
        llm_score = scores.grok if scores.llm_source == 'grok' else scores.groq
        if llm_score is not None:
            weighted_sum += weights.get('llm', 0) * llm_score
        
        # FactCheck contribution
        if scores.factcheck is not None:
            weighted_sum += weights.get('factcheck', 0) * scores.factcheck
        
        # Heuristics contribution
        weighted_sum += weights.get('heuristics', 0) * heuristics_score
        
        return max(0.0, min(1.0, weighted_sum))
    
    def _determine_verdict(self, final_score: float) -> Tuple[str, float]:
        """
        Determine standardized verdict from final score
        
        Returns:
            Tuple of (standardized_verdict, confidence_0-1)
        """
        thresholds = self.config["thresholds"]["final_verdict"]
        
        if final_score >= thresholds["true"]:
            verdict = "TRUE"
            confidence = 0.5 + (final_score - 0.5) * 2
        elif final_score <= thresholds["false"]:
            verdict = "FALSE"
            confidence = 0.5 + (0.5 - final_score) * 2
        elif thresholds["mixed"][0] <= final_score <= thresholds["mixed"][1]:
            verdict = "MIXED"
            confidence = 1.0 - abs(final_score - 0.5) * 2
        else:
            verdict = "UNVERIFIABLE"
            confidence = 0.5
        
        # Cap confidence
        confidence = min(0.95, max(0.5, confidence))
        
        return verdict, confidence
    
    def _generate_explanation(self, scores: ComponentScores, weights: Dict,
                            final_score: float, verdict: str) -> str:
        """Generate human-readable explanation (No RAG references)"""
        components = []
        
        if weights.get('ml', 0) > 0.2:
            components.append("AI text analysis")
        if weights.get('llm', 0) > 0.2:
            components.append(f"{scores.llm_source.upper()} reasoning")
        if weights.get('factcheck', 0) > 0.15:
            components.append("fact-check database")
        if weights.get('heuristics', 0) > 0.1:
            components.append("pattern detection")
        
        if components:
            explanation = f"Analysis based on {', '.join(components)}. "
        else:
            explanation = "Analysis based on available verification methods. "
        
        # Add verdict-specific guidance
        guidance = {
            "TRUE": "This appears to be reliable information from credible sources.",
            "FALSE": "Shows strong signs of misinformation. Verify from trusted sources.",
            "MIXED": "Contains both accurate and questionable elements.",
            "UNVERIFIABLE": "Unable to verify. Additional fact-checking is recommended."
        }
        
        explanation += guidance.get(verdict, "Please verify this information.")
        
        return explanation
    
    def _build_result(self, final_score: float, verdict: str, confidence: float,
                     calibrated_scores: ComponentScores, weights: Dict,
                     explanation: str, llm_source: str) -> Dict[str, Any]:
        """Build final result dictionary"""
        # Get category and display info from centralized normalizer
        category = verdict_to_category(verdict)
        display_label = get_display_label(verdict)
        display_class = 'verified' if 'TRUE' in verdict else ('fake' if 'FALSE' in verdict else 'suspicious')
        
        # Build component scores dict (no RAG)
        comp_scores_dict = {
            'ml': round(calibrated_scores.ml, 3),
            llm_source: round(calibrated_scores.grok if llm_source == 'grok' else (calibrated_scores.groq or 0.5), 3),
            'factcheck': round(calibrated_scores.factcheck or 0.5, 3),
            'heuristics': round(calibrated_scores.heuristics, 3)
        }
        
        return {
            'verdict': verdict,
            'display_label': display_label,
            'category': category,
            'display_class': display_class,
            'confidence': round(confidence, 1),
            'score': round(final_score, 3),
            'component_scores': comp_scores_dict,
            'weights': {k: round(v, 3) for k, v in weights.items()},
            'explanation': explanation,
            'llm_source': llm_source,
            'timestamp': datetime.now().isoformat()
        }


# Factory function
_scorer_instance = None

def get_enhanced_scorer(config: Optional[Dict] = None) -> EnhancedScoringSystem:
    """Get EnhancedScoringSystem instance (singleton pattern)"""
    global _scorer_instance
    if _scorer_instance is None:
        _scorer_instance = EnhancedScoringSystem(config)
    return _scorer_instance


def test_enhanced_scoring():
    """Test the enhanced scoring system"""
    scorer = EnhancedScoringSystem()
    
    # Test case 1: Likely fake
    print("\n" + "="*60)
    print("Test Case 1: Likely Fake News")
    print("="*60)
    
    ml_result = {'label': 'FAKE', 'score': 0.85, 'confidence': 0.90}
    llm_result = {'verdict': 'LIKELY_FALSE', 'confidence': 80, 'source': 'groq'}
    text_indicators = {'has_clickbait': True, 'text': 'BREAKING: SHOCKING discovery!'}
    
    result = scorer.calculate_final_score(
        ml_result=ml_result,
        llm_result=llm_result,
        text_indicators=text_indicators
    )
    
    print(f"Result: {result['verdict']} ({result['confidence']:.1f}% confidence)")
    print(f"Category: {result['category']}")
    print(f"Display Label: {result['display_label']}")
    print(f"Score: {result['score']:.3f}")
    print(f"Explanation: {result['explanation']}")
    
    # Test case 2: Likely true
    print("\n" + "="*60)
    print("Test Case 2: Likely True News")
    print("="*60)
    
    ml_result2 = {'label': 'REAL', 'score': 0.90, 'confidence': 0.95}
    llm_result2 = {'verdict': 'LIKELY_TRUE', 'confidence': 85, 'source': 'grok'}
    text_indicators2 = {'has_verification': True, 'text': 'According to official sources...'}
    
    result2 = scorer.calculate_final_score(
        ml_result=ml_result2,
        llm_result=llm_result2,
        text_indicators=text_indicators2
    )
    
    print(f"Result: {result2['verdict']} ({result2['confidence']:.1f}% confidence)")
    print(f"Category: {result2['category']}")
    print(f"Display Label: {result2['display_label']}")
    print(f"Score: {result2['score']:.3f}")
    print(f"Explanation: {result2['explanation']}")
    
    return result, result2


if __name__ == "__main__":
    test_enhanced_scoring()