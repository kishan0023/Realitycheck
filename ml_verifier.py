# ml_verifier.py
# ============================================
# FAKE NEWS CLASSIFIER (HEURISTIC-FIRST APPROACH)
# Uses ML as advisory only, not primary decision maker
# ============================================

import os
import warnings
import re
import json
import numpy as np
from typing import Dict, List, Tuple, Any

warnings.filterwarnings("ignore")

# Try to load ML model but don't rely on it
MODEL_NAME = "jy46604790/Fake-News-Bert-Detect"
classifier = None
MODEL_READY = False

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    
    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        truncation=True,
        max_length=512,
        device=-1
    )
    
    MODEL_READY = True
    print(f"✅ ML Model Loaded (advisory only): {MODEL_NAME}")
    
except Exception as e:
    print(f"⚠️ ML Model not available, using heuristic analysis only: {e}")
    MODEL_READY = False


# ============================================
# CREDIBLE SOURCES DATABASE
# ============================================

CREDIBLE_SOURCES = {
    # Major International News
    'reuters.com': 0.98,
    'apnews.com': 0.97,
    'bbc.com': 0.96,
    'bbc.co.uk': 0.96,
    'cnn.com': 0.90,
    'nytimes.com': 0.92,
    'washingtonpost.com': 0.91,
    'theguardian.com': 0.90,
    'wsj.com': 0.92,
    'bloomberg.com': 0.93,
    'economist.com': 0.94,
    
    # Indian News
    'thehindu.com': 0.94,
    'ndtv.com': 0.88,
    'news18.com': 0.85,
    'indianexpress.com': 0.89,
    'hindustantimes.com': 0.86,
    'timesofindia.indiatimes.com': 0.80,
    'economictimes.indiatimes.com': 0.83,
    'businesstoday.in': 0.82,
    'moneycontrol.com': 0.81,
    
    # Fact-Checking Sites
    'altnews.in': 0.92,
    'boomlive.in': 0.91,
    'factly.in': 0.90,
    'vishvasnews.com': 0.89,
    'factcheck.org': 0.95,
    'politifact.com': 0.94,
    'snopes.com': 0.93,
    
    # Government & Official
    'pib.gov.in': 0.98,
    'gov.in': 0.97,
    'who.int': 0.98,
    'un.org': 0.97,
    'nasa.gov': 0.98,
    'edu': 0.92,
    
    # Science & Research
    'nature.com': 0.96,
    'science.org': 0.96,
    'sciencedirect.com': 0.95,
    'pubmed.ncbi.nlm.nih.gov': 0.97,
    'researchgate.net': 0.85,
}

FAKE_SOURCES = {
    'conspiracy': 0.15,
    'truth': 0.20,
    'exposed': 0.15,
    'leaks': 0.20,
    'anonymous': 0.25,
    'viral': 0.30,
    'clickbait': 0.15,
    'sensational': 0.20,
    'rumor': 0.20,
    'hoax': 0.10,
    'alien': 0.15,
    'miracle': 0.20,
    'secret': 0.30,
    'shocking': 0.25,
    'breaking': 0.35,
}


# ============================================
# TEXT PATTERN ANALYSIS
# ============================================

REAL_NEWS_INDICATORS = [
    # Attribution patterns
    'according to', 'said', 'stated', 'reported', 'announced', 'confirmed',
    'told reporters', 'in a statement', 'in an interview', 'sources say',
    
    # Research patterns
    'study', 'research', 'published', 'journal', 'university', 'scientists',
    'researchers', 'findings', 'data shows', 'evidence', 'analysis',
    
    # Official patterns
    'official', 'government', 'ministry', 'department', 'agency',
    'spokesperson', 'authorities', 'police', 'court', 'ruling',
    
    # Numerical precision
    'percent', 'percentage', 'million', 'billion', 'according to data',
    'statistics show', 'survey', 'poll', 'census',
]

FAKE_NEWS_INDICATORS = [
    # Sensationalism
    'shocking', 'breaking', 'viral', 'exposed', 'secret', 'miracle',
    '100%', 'overnight', 'instant', 'amazing', 'incredible', 'unbelievable',
    
    # Clickbait
    'you won\'t believe', 'what happens next', 'number', 'will shock you',
    'doctors hate', 'this one trick', 'before and after', 'the truth about',
    
    # Conspiracy
    'deep state', 'cover-up', 'they don\'t want you to know',
    'mainstream media', 'big pharma', 'global elite', 'new world order',
    'illuminati', 'secret society', 'hidden agenda',
    
    # Absurd claims
    'aliens', 'ufo', 'extraterrestrial', 'time travel', 'flat earth',
    'miracle cure', 'supernatural', 'paranormal', 'telepathy',
    
    # Emotional manipulation
    'outrage', 'furious', 'destroyed', 'slammed', 'eviscerated',
    'obliterated', 'annihilated', 'crushed', 'devastated',
]

# Words that appear in both real and fake news
NEUTRAL_WORDS = ['news', 'update', 'latest', 'today', 'yesterday', 'report']


def analyze_source_credibility(source: str, url: str) -> Dict[str, Any]:
    """Analyze source credibility"""
    source_lower = source.lower()
    url_lower = url.lower()
    
    credibility_score = 0.5
    source_type = "unknown"
    
    # Check known credible sources
    for cred_source, score in CREDIBLE_SOURCES.items():
        if cred_source in source_lower or cred_source in url_lower:
            credibility_score = max(credibility_score, score)
            source_type = "credible"
            break
    
    # Check fake sources
    if source_type == "unknown":
        for fake_source, penalty in FAKE_SOURCES.items():
            if fake_source in source_lower or fake_source in url_lower:
                credibility_score = min(credibility_score, penalty)
                source_type = "suspicious"
                break
    
    # Check domain TLD
    if '.edu' in url_lower or '.gov' in url_lower:
        credibility_score = max(credibility_score, 0.92)
        source_type = "educational" if '.edu' in url_lower else "government"
    
    if '.org' in url_lower:
        credibility_score = max(credibility_score, 0.80)
    
    return {
        'score': credibility_score,
        'type': source_type,
        'is_credible': credibility_score >= 0.75,
        'is_suspicious': credibility_score <= 0.35
    }


def analyze_text_patterns(text: str) -> Dict[str, Any]:
    """Comprehensive text pattern analysis"""
    text_lower = text.lower()
    words = text_lower.split()
    
    # Count indicators
    real_count = sum(1 for ind in REAL_NEWS_INDICATORS if ind in text_lower)
    fake_count = sum(1 for ind in FAKE_NEWS_INDICATORS if ind in text_lower)
    
    # Check for specific patterns
    has_attribution = any(ind in text_lower for ind in ['according to', 'said', 'stated', 'reported'])
    has_research = any(ind in text_lower for ind in ['study', 'research', 'published', 'journal'])
    has_official = any(ind in text_lower for ind in ['official', 'government', 'ministry', 'spokesperson'])
    
    has_sensational = any(ind in text_lower for ind in ['shocking', 'breaking', 'viral', 'exposed', 'secret'])
    has_clickbait = any(ind in text_lower for ind in ['you won\'t believe', 'shock you', 'doctors hate'])
    has_conspiracy = any(ind in text_lower for ind in ['cover-up', 'they don\'t want you to know', 'big pharma'])
    has_absurd = any(ind in text_lower for ind in ['aliens', 'ufo', 'miracle cure', 'time travel'])
    
    # Punctuation analysis
    exclamation_count = text.count('!')
    question_count = text.count('?')
    all_caps_ratio = sum(1 for c in text[:300] if c.isupper()) / max(1, len(text[:300]))
    
    # Quote analysis (journalistic style)
    quote_count = text.count('"') + text.count('"') + text.count("'")
    
    # Length analysis
    word_count = len(words)
    avg_word_length = sum(len(w) for w in words) / max(1, word_count)
    
    # Calculate scores
    real_score = min(1.0, (real_count * 0.1) + 
                    (0.15 if has_attribution else 0) +
                    (0.15 if has_research else 0) +
                    (0.10 if has_official else 0) +
                    (0.05 if quote_count >= 4 else 0) +
                    (0.05 if word_count > 100 else 0))
    
    fake_score = min(1.0, (fake_count * 0.12) +
                    (0.15 if has_sensational else 0) +
                    (0.15 if has_clickbait else 0) +
                    (0.20 if has_conspiracy else 0) +
                    (0.20 if has_absurd else 0) +
                    (0.10 if exclamation_count > 3 else 0) +
                    (0.10 if all_caps_ratio > 0.2 else 0))
    
    # Normalize scores
    total = real_score + fake_score
    if total > 0:
        normalized_real = real_score / total
        normalized_fake = fake_score / total
    else:
        normalized_real = 0.5
        normalized_fake = 0.5
    
    return {
        'real_score': normalized_real,
        'fake_score': normalized_fake,
        'real_indicators': real_count,
        'fake_indicators': fake_count,
        'has_attribution': has_attribution,
        'has_research': has_research,
        'has_official': has_official,
        'has_sensational': has_sensational,
        'has_clickbait': has_clickbait,
        'has_conspiracy': has_conspiracy,
        'has_absurd': has_absurd,
        'exclamation_count': exclamation_count,
        'question_count': question_count,
        'all_caps_ratio': all_caps_ratio,
        'quote_count': quote_count,
        'word_count': word_count,
    }


def get_ml_prediction(text: str) -> Dict[str, Any]:
    """Get ML prediction (advisory only)"""
    if not MODEL_READY or not text or len(text.strip()) < 20:
        return {'real_prob': 0.5, 'fake_prob': 0.5, 'available': False}
    
    try:
        cleaned_text = re.sub(r'\s+', ' ', text)[:512]
        result = classifier(cleaned_text)[0]
        
        raw_label = result["label"].upper()
        raw_score = result["score"]
        
        # Parse output
        if "LABEL_0" in raw_label or "FAKE" in raw_label:
            fake_prob = raw_score
            real_prob = 1 - raw_score
        elif "LABEL_1" in raw_label or "REAL" in raw_label:
            real_prob = raw_score
            fake_prob = 1 - raw_score
        else:
            real_prob = 0.5
            fake_prob = 0.5
        
        # CRITICAL: Apply strong calibration to fix model bias
        # The model is heavily biased toward FAKE, so we adjust
        calibrated_real = real_prob * 1.5  # Boost real probability
        calibrated_fake = fake_prob * 0.6  # Reduce fake probability
        
        # Normalize
        total = calibrated_real + calibrated_fake
        if total > 0:
            calibrated_real = calibrated_real / total
            calibrated_fake = calibrated_fake / total
        
        return {
            'real_prob': min(1.0, max(0.0, calibrated_real)),
            'fake_prob': min(1.0, max(0.0, calibrated_fake)),
            'raw_real': real_prob,
            'raw_fake': fake_prob,
            'available': True
        }
        
    except Exception as e:
        print(f"⚠️ ML prediction error: {e}")
        return {'real_prob': 0.5, 'fake_prob': 0.5, 'available': False, 'error': str(e)}


def predict_fake_news(text: str, source: str = "", url: str = "") -> dict:
    """
    Main prediction function using heuristic-first approach
    """
    if not text or len(text.strip()) < 20:
        return {
            "verdict": "UNVERIFIABLE",
            "confidence": 0.5,
            "score": 0.5,
            "explanation": "Insufficient text for analysis.",
            "method": "insufficient_data"
        }
    
    # Analyze source credibility
    source_analysis = analyze_source_credibility(source, url)
    
    # Analyze text patterns
    text_analysis = analyze_text_patterns(text)
    
    # Get ML prediction (advisory only)
    ml_prediction = get_ml_prediction(text)
    
    # Combine scores with weights
    # Heuristic analysis is primary (70% weight), ML is advisory (30% weight)
    heuristic_real = text_analysis['real_score']
    heuristic_fake = text_analysis['fake_score']
    
    if ml_prediction['available']:
        ml_real = ml_prediction['real_prob']
        ml_fake = ml_prediction['fake_prob']
        
        # Weighted combination
        final_real = (heuristic_real * 0.7) + (ml_real * 0.3)
        final_fake = (heuristic_fake * 0.7) + (ml_fake * 0.3)
    else:
        final_real = heuristic_real
        final_fake = heuristic_fake
    
    # Apply source credibility adjustment
    source_cred = source_analysis['score']
    if source_cred > 0.7:
        final_real = final_real * (0.8 + source_cred * 0.3)
        final_fake = final_fake * (1.2 - source_cred * 0.3)
    elif source_cred < 0.4:
        final_real = final_real * (1.2 - source_cred * 0.5)
        final_fake = final_fake * (0.8 + source_cred * 0.5)
    
    # Normalize
    total = final_real + final_fake
    if total > 0:
        final_real = final_real / total
        final_fake = final_fake / total
    else:
        final_real = 0.5
        final_fake = 0.5
    
    # Determine verdict
    confidence = max(final_real, final_fake)
    
    if confidence < 0.55:
        verdict = "UNVERIFIABLE"
    elif final_real > final_fake:
        if final_real >= 0.85:
            verdict = "TRUE"
        elif final_real >= 0.70:
            verdict = "LIKELY_TRUE"
        else:
            verdict = "TRUE"
    else:
        if final_fake >= 0.85:
            verdict = "FALSE"
        elif final_fake >= 0.70:
            verdict = "LIKELY_FALSE"
        else:
            verdict = "FALSE"
    
    # Generate explanation
    explanation = generate_explanation(
        verdict, confidence, final_real, final_fake,
        source_analysis, text_analysis, ml_prediction
    )
    
    return {
        "label": "REAL" if final_real > final_fake else "FAKE",
        "confidence": confidence,
        "score": confidence,
        "verdict": verdict,
        "is_confident": confidence >= 0.55,
        "real_probability": final_real,
        "fake_probability": final_fake,
        "source_credibility": source_analysis['score'],
        "source_type": source_analysis['type'],
        "text_analysis": text_analysis,
        "ml_available": ml_prediction['available'],
        "explanation": explanation,
        "method": "heuristic_primary",
        "model": MODEL_NAME if MODEL_READY else "heuristic_only"
    }


def generate_explanation(verdict: str, confidence: float, real_prob: float, 
                        fake_prob: float, source_analysis: Dict, 
                        text_analysis: Dict, ml_prediction: Dict) -> str:
    """Generate human-readable explanation"""
    parts = []
    
    # Source information
    if source_analysis['is_credible']:
        parts.append(f"Source appears credible (score: {source_analysis['score']*100:.0f}%)")
    elif source_analysis['is_suspicious']:
        parts.append(f"Source has low credibility (score: {source_analysis['score']*100:.0f}%)")
    
    # Text analysis
    if text_analysis['has_attribution']:
        parts.append("contains proper attribution")
    if text_analysis['has_research']:
        parts.append("references research/studies")
    if text_analysis['has_official']:
        parts.append("cites official sources")
    if text_analysis['has_sensational']:
        parts.append("uses sensational language")
    if text_analysis['has_clickbait']:
        parts.append("contains clickbait patterns")
    if text_analysis['has_conspiracy']:
        parts.append("references conspiracy theories")
    if text_analysis['has_absurd']:
        parts.append("makes extraordinary claims")
    
    # Build explanation
    if verdict in ['TRUE', 'LIKELY_TRUE']:
        if parts:
            explanation = f"This appears to be reliable news. The article {', '.join(parts[:3])}."
        else:
            explanation = f"Analysis suggests this is likely true (confidence: {confidence*100:.0f}%)."
    elif verdict in ['FALSE', 'LIKELY_FALSE']:
        if parts:
            explanation = f"This shows signs of misinformation. The article {', '.join(parts[:3])}."
        else:
            explanation = f"Analysis suggests this may be misleading (confidence: {confidence*100:.0f}%)."
    else:
        explanation = "Unable to make a confident determination. The content is ambiguous or lacks clear indicators."
    
    # Add confidence
    explanation += f" Real probability: {real_prob*100:.0f}%, Fake probability: {fake_prob*100:.0f}%."
    
    return explanation


def get_verdict_from_ml(text: str, source: str = "", url: str = "") -> dict:
    """
    Get a clean verdict (wrapper for compatibility)
    """
    result = predict_fake_news(text, source, url)
    
    return {
        'verdict': result['verdict'],
        'confidence': result['confidence'],
        'score': result['confidence'],
        'label': result['label'],
        'is_confident': result['is_confident'],
        'real_probability': result['real_probability'],
        'fake_probability': result['fake_probability'],
        'source_credibility': result['source_credibility'],
        'explanation': result['explanation'],
        'text_analysis': result['text_analysis'],
        'method': result['method']
    }


# ============================================
# TEST FUNCTION
# ============================================

def test_ml_verifier():
    """Test the verifier with various claims"""
    print("\n" + "="*70)
    print("🧪 Testing ML Verifier (Heuristic-First Approach)")
    print("="*70)
    
    test_cases = [
        {
            "text": "Scientists at Harvard University have published a new study in Nature confirming that climate change is accelerating due to human activity. According to the research, global temperatures have risen 1.2°C since pre-industrial times.",
            "source": "Reuters",
            "url": "https://reuters.com/climate-study",
            "expected": "TRUE"
        },
        {
            "text": "The government today announced a new infrastructure plan worth $1 trillion over five years, according to an official statement from the Finance Ministry.",
            "source": "The Hindu",
            "url": "https://thehindu.com/business/infrastructure-plan",
            "expected": "TRUE"
        },
        {
            "text": "BREAKING: SECRET MIRACLE CURE FOR ALL DISEASES DISCOVERED!!! Big Pharma doesn't want you to know about this!!! Works 100% of the time!!!",
            "source": "Natural Cures",
            "url": "https://miracle-cures.com/secret",
            "expected": "FALSE"
        },
        {
            "text": "ALIENS SPOTTED NEAR AREA 51!!! Government COVER-UP exposed!!! Witnesses claim they were ABDUCTED!!!",
            "source": "Alien Truth",
            "url": "https://alien-truth.com/area51",
            "expected": "FALSE"
        },
        {
            "text": "The Reserve Bank has kept interest rates unchanged at 6.5% citing inflation concerns, Governor Shaktikanta Das said in a press conference today.",
            "source": "NDTV",
            "url": "https://ndtv.com/business/rbi-rates",
            "expected": "TRUE"
        },
    ]
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n📝 Test Case {i}:")
        print(f"   Text: {case['text'][:80]}...")
        print(f"   Source: {case['source']}")
        print(f"   Expected: {case['expected']}")
        
        result = get_verdict_from_ml(case['text'], case['source'], case['url'])
        
        # Determine status
        if result['verdict'] in ['TRUE', 'LIKELY_TRUE'] and case['expected'] == 'TRUE':
            status = "✅"
        elif result['verdict'] in ['FALSE', 'LIKELY_FALSE'] and case['expected'] == 'FALSE':
            status = "✅"
        else:
            status = "❌"
        
        print(f"   {status} Verdict: {result['verdict']}")
        print(f"      Confidence: {result['confidence']*100:.1f}%")
        print(f"      Real Prob: {result['real_probability']*100:.1f}%")
        print(f"      Fake Prob: {result['fake_probability']*100:.1f}%")
        print(f"      Source Credibility: {result['source_credibility']*100:.0f}%")
        print(f"      Explanation: {result['explanation'][:100]}...")


if __name__ == "__main__":
    test_ml_verifier()