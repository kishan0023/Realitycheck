"""
Unified Fake News Verifier – FULL INTEGRATION (No RAG)
With enhanced hard override that checks URL, source field, and article text.
"""

import os
import time
import numpy as np
import re
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from urllib.parse import urlparse
from dotenv import load_dotenv

# Import normalization utilities
from verdict_utils import (
    normalize_verdict, normalize_confidence,
    verdict_to_category, get_display_label,
    verdict_to_probability, determine_verdict
)

# Import text analysis
from shared_utils import analyze_text_indicators, get_source_credibility

# Fact/opinion classifier
from fact_opinion_classifier import classify_fact_opinion

# Web search for cross‑verification
from web_search import search_web

# Optional claim extraction
try:
    from claim_extractor import extract_claims
    CLAIM_EXTRACTOR = True
except ImportError:
    CLAIM_EXTRACTOR = False
    def extract_claims(text, min_length=20):
        return [s.strip() for s in text.split('.') if len(s.strip()) >= min_length]

# Import ML and Groq
from ml_verifier_wrapper import get_ml_verifier
from enhanced_groq_verifier_fixed import EnhancedGroqVerifier

# Optional components
FACTCHECK_AVAILABLE = False
GROK_AVAILABLE = False
try:
    from google_factcheck import get_factcheck_client
    FACTCHECK_AVAILABLE = True
except ImportError:
    pass
try:
    from grok_verifier import get_grok_verifier
    GROK_AVAILABLE = True
except ImportError:
    pass

load_dotenv()

# Debunk pattern
DEBUNK_PATTERN = re.compile(
    r"\b(misrepresented|misleadingly used|false claim|debunked|fact-check|"
    r"fact check|fake video|old video|not true|hoax|exposed as fake)\b", re.I
)

# Trusted domains for hard override and cross‑verification
TRUSTED_NEWS_DOMAINS = {
    'deccanherald.com', 'timesofindia.indiatimes.com', 'indianexpress.com',
    'thehindu.com', 'bbc.com', 'reuters.com', 'apnews.com', 'ndtv.com',
    'news18.com', 'hindustantimes.com', 'firstpost.com', 'theguardian.com',
    'cnn.com', 'nytimes.com', 'wsj.com', 'bloomberg.com', 'economist.com',
    'altnews.in', 'boomlive.in', 'factly.in', 'vishvasnews.com'
}

# Keywords that indicate a factual news report (not opinion/hoax)
NEWS_REPORT_KEYWORDS = [
    'death threats', 'received', 'alleged', 'claimed', 'according to',
    'said', 'told', 'reported', 'confirmed', 'announced', 'threats',
    'attack', 'arrested', 'charged', 'sentenced', 'launched', 'inaugurated'
]

# Common stop words for keyword extraction
STOP_WORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'on', 'in', 'at', 'to', 'for',
    'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'get',
    'gets', 'got', 'getting', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
    'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its',
    'our', 'their', 'this', 'that', 'these', 'those', 'some', 'any', 'no',
    'yes', 'not', 'so', 'very', 'just', 'but', 'like', 'will', 'would',
    'could', 'should', 'may', 'might', 'must', 'up', 'down', 'out', 'over',
    'under', 'again', 'further', 'then', 'once', 'here', 'there', 'all',
    'both', 'each', 'few', 'more', 'most', 'other', 'such', 'only', 'own',
    'same', 'than', 'then', 'too', 'very'
}

def extract_keywords(title: str) -> str:
    """Extract important keywords from title for better search."""
    quoted = re.findall(r'"([^"]+)"', title)
    clean = re.sub(r'[^\w\s]', ' ', title.lower())
    words = clean.split()
    keywords = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    keyword_str = ' '.join(keywords[:10])
    if quoted:
        return quoted[0] + ' ' + keyword_str
    return keyword_str

def get_domain_from_url(url: str) -> str:
    """Extract domain from URL."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        return domain.replace('www.', '')
    except:
        return ''

def jaccard_similarity(text1: str, text2: str) -> float:
    def normalise(t):
        t = re.sub(r'[^\w\s]', '', t.lower())
        return set(t.split())
    set1 = normalise(text1)
    set2 = normalise(text2)
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)

def deduplicate_claims(claims: List[str], threshold: float = 0.85) -> List[str]:
    sorted_claims = sorted(claims, key=len, reverse=True)
    kept = []
    for claim in sorted_claims:
        if not any(jaccard_similarity(claim, existing) > threshold for existing in kept):
            kept.append(claim)
    kept.sort(key=lambda c: next(i for i, orig in enumerate(claims) if orig == c))
    return kept


class UnifiedVerifier:
    def __init__(self, version: str = "auto"):
        print(f"\n{'='*60}")
        print(f"🚀 Initializing Unified Verifier v{version} (FULL INTEGRATION + Hard Override)")
        print(f"{'='*60}")

        self.ml_verifier = None
        self.groq_verifier = None
        self.factcheck_client = None
        self.grok_verifier = None

        self.components_available = {
            'ml': False, 'groq': False, 'factcheck': False, 'grok': False, 'heuristics': True
        }

        # Initialize ML
        try:
            self.ml_verifier = get_ml_verifier()
            if self.ml_verifier:
                self.components_available['ml'] = True
                print("✅ ML Verifier loaded")
        except Exception as e:
            print(f"⚠️ ML Verifier init failed: {e}")

        # Initialize Groq
        try:
            self.groq_verifier = EnhancedGroqVerifier()
            if self.groq_verifier and self.groq_verifier.client:
                self.components_available['groq'] = True
                print("✅ Groq Verifier loaded")
        except Exception as e:
            print(f"⚠️ Groq Verifier init failed: {e}")

        # Initialize Google FactCheck
        if FACTCHECK_AVAILABLE:
            try:
                self.factcheck_client = get_factcheck_client()
                if self.factcheck_client:
                    self.components_available['factcheck'] = True
                    print("✅ Google FactCheck loaded")
            except Exception as e:
                print(f"⚠️ FactCheck init failed: {e}")

        # Initialize Grok
        if GROK_AVAILABLE:
            try:
                self.grok_verifier = get_grok_verifier()
                if self.grok_verifier:
                    self.components_available['grok'] = True
                    print("✅ Grok Verifier loaded")
            except Exception as e:
                print(f"⚠️ Grok init failed: {e}")

        self.version = version
        self.config = self._get_version_config(version)
        self._last_web_evidence = []

        # Misleading patterns
        self.false_reasoning_patterns = [
            'not confirmed', 'unverified', 'cannot verify', 'cannot confirm',
            'no evidence', 'no credible', 'no reliable', 'unsupported',
            'unsubstantiated', 'lack of evidence', 'without evidence',
            'unauthenticated', 'misinformation', 'disinformation', 'fake',
            'hoax', 'debunked', 'false claim', 'not true', 'fabricated',
            'doctored', 'photoshopped', 'manipulated', 'ai-generated', 'deepfake',
            'anonymous source', 'unnamed source', 'unverified source',
            'out of context', 'misleading context', 'false context',
        ]
        self.strong_false_patterns = [
            'completely false', 'entirely fabricated', 'proven hoax',
            'confirmed fake', 'debunked', 'no truth', 'blatant misinformation',
        ]
        self.supporting_patterns = [
            'confirmed', 'verified', 'supported', 'evidence shows',
            'according to', 'official', 'authentic', 'genuine',
            'accurate', 'correct', 'consistent with', 'corroborated',
            'documented', 'proven', 'factual', 'true', 'real', 'legitimate',
        ]

        available_count = sum(self.components_available.values())
        print(f"\n📊 Components: {available_count}/4 available (No RAG)")
        print(f"   ML:          {'✅' if self.components_available['ml'] else '❌'}")
        print(f"   Groq AI:     {'✅' if self.components_available['groq'] else '❌'}")
        print(f"   FactCheck:   {'✅' if self.components_available['factcheck'] else '❌'}")
        print(f"   Grok AI:     {'✅' if self.components_available['grok'] else '❌'}")
        print(f"   Opinion Clf: ✅")
        print(f"   Multi‑claim: {'✅' if CLAIM_EXTRACTOR else '❌ (fallback split)'}")
        print(f"   Cross‑verify: ✅")
        print(f"   Hard Override: ✅ (trusted news sources)")
        print(f"{'='*60}\n")

    def _get_version_config(self, version: str) -> Dict[str, Any]:
        configs = {
            "basic": {
                "use_ml": True, "use_groq": True, "use_grok": False, "use_factcheck": False,
                "weights": {"ml": 0.40, "groq": 0.40, "heuristics": 0.20}
            },
            "enhanced": {
                "use_ml": True, "use_groq": True, "use_grok": False, "use_factcheck": True,
                "weights": {"ml": 0.25, "groq": 0.30, "factcheck": 0.20, "heuristics": 0.25}
            },
            "full": {
                "use_ml": True, "use_groq": True, "use_grok": True, "use_factcheck": True,
                "weights": {"ml": 0.20, "groq": 0.25, "grok": 0.20, "factcheck": 0.20, "heuristics": 0.15}
            },
            "fast": {
                "use_ml": True, "use_groq": False, "use_grok": False, "use_factcheck": True,
                "weights": {"ml": 0.55, "factcheck": 0.30, "heuristics": 0.15}
            }
        }
        # Add cross_verify weight to all configs
        for cfg in configs.values():
            cfg['weights']['cross_verify'] = 0.15
            total = sum(cfg['weights'].values())
            cfg['weights'] = {k: v/total for k, v in cfg['weights'].items()}
        return configs.get(version, configs["enhanced"])

    def _detect_misleading_from_reasoning(self, reasoning: str) -> Dict:
        if not reasoning:
            return {'is_misleading': False, 'confidence': 0, 'patterns_found': [], 'severity': 'none', 'pattern_count': 0}
        if isinstance(reasoning, list):
            reasoning = " ".join(str(r) for r in reasoning)
        reasoning_lower = reasoning.lower()
        patterns_found = []
        for pattern in self.strong_false_patterns:
            if pattern in reasoning_lower:
                patterns_found.append(f"STRONG: {pattern}")
        if patterns_found:
            return {'is_misleading': True, 'confidence': 95, 'patterns_found': patterns_found, 'severity': 'critical', 'pattern_count': len(patterns_found)}
        for pattern in self.false_reasoning_patterns:
            if pattern in reasoning_lower:
                patterns_found.append(pattern)
        pattern_count = len(patterns_found)
        if pattern_count >= 4:
            severity, confidence = 'high', 90
        elif pattern_count >= 3:
            severity, confidence = 'medium', 85
        elif pattern_count >= 2:
            severity, confidence = 'low', 80
        elif pattern_count >= 1:
            severity, confidence = 'minimal', 55
        else:
            severity, confidence = 'none', 0
        return {'is_misleading': pattern_count >= 2 and severity in ['high', 'medium', 'low'],
                'confidence': confidence, 'patterns_found': patterns_found,
                'severity': severity, 'pattern_count': pattern_count}

    def _detect_supporting_from_reasoning(self, reasoning: str) -> Dict:
        if not reasoning:
            return {'is_supporting': False, 'confidence': 0, 'patterns_found': [], 'pattern_count': 0}
        if isinstance(reasoning, list):
            reasoning = " ".join(str(r) for r in reasoning)
        reasoning_lower = reasoning.lower()
        patterns_found = [p for p in self.supporting_patterns if p in reasoning_lower]
        pattern_count = len(patterns_found)
        if pattern_count >= 4: confidence = 90
        elif pattern_count >= 3: confidence = 80
        elif pattern_count >= 2: confidence = 70
        elif pattern_count >= 1: confidence = 55
        else: confidence = 0
        return {'is_supporting': pattern_count >= 2,
                'confidence': confidence, 'patterns_found': patterns_found, 'pattern_count': pattern_count}

    def _translate_for_search(self, text: str) -> str:
        hindi_chars = any('\u0900' <= c <= '\u097F' for c in text)
        if not hindi_chars:
            return text
        hindi_to_english = {
            'वीडियो': 'video', 'वायरल': 'viral', 'फर्जी': 'fake',
            'झूठ': 'false', 'दावा': 'claim', 'सच': 'truth',
            'फैक्ट': 'fact', 'चेक': 'check', 'पुराना': 'old',
            'असली': 'real', 'नकली': 'fake', 'भ्रामक': 'misleading',
            'सोशल मीडिया': 'social media', 'खबर': 'news', 'अफवाह': 'rumor',
        }
        english_terms = []
        text_lower = text.lower()
        for hindi, english in hindi_to_english.items():
            if hindi in text_lower:
                english_terms.append(english)
        english_words = re.findall(r'[a-zA-Z]+', text)
        english_terms.extend(english_words[:5])
        if english_terms:
            return ' '.join(english_terms[:10])
        return text

    def _cross_verify_claim(self, title: str) -> Dict[str, Any]:
        try:
            search_query = extract_keywords(title)
            if not search_query:
                search_query = title[:150]
            print(f"   🌐 Cross-verify search query: '{search_query}'")
            web_results = search_web(search_query, max_results=10)
            if not web_results:
                return {"corroborating_count": 0, "sources_found": [], "probability": 0.5}

            trusted_found = []
            for result in web_results:
                url = result.get('url', '')
                for domain in TRUSTED_NEWS_DOMAINS:
                    if domain in url:
                        trusted_found.append(domain)
                        break

            unique_trusted = list(set(trusted_found))
            count = len(unique_trusted)

            if count == 0:
                return {"corroborating_count": 0, "sources_found": [], "probability": 0.5}

            if count == 1:
                prob = 0.70
            elif count == 2:
                prob = 0.85
            else:
                prob = min(0.95, 0.85 + (count - 2) * 0.05)

            print(f"   🌐 Found {count} trusted sources: {unique_trusted}")
            return {
                "corroborating_count": count,
                "sources_found": unique_trusted,
                "probability": prob,
                "confidence": min(95, 70 + count * 8)
            }
        except Exception as e:
            print(f"   ⚠️ Cross-verification error: {e}")
            return {"corroborating_count": 0, "sources_found": [], "probability": 0.5}

    def _get_component_probabilities(self, title: str, summary: str, link: str) -> Dict:
        results = {}
        print(f"\n📡 Gathering component predictions...")

        # ---- 1. ML Verifier ----
        if self.config.get("use_ml") and self.components_available.get('ml') and self.ml_verifier:
            try:
                ml_result = self.ml_verifier.verify(title, summary)
                if ml_result:
                    ml_verdict = normalize_verdict(ml_result.get('verdict', 'UNVERIFIABLE'))
                    ml_confidence = normalize_confidence(ml_result.get('confidence', 0.5), "ml", "0-100")
                    ml_prob = verdict_to_probability(ml_verdict)
                    adjusted_prob = 0.5 + (ml_prob - 0.5) * (ml_confidence / 100)
                    results['ml'] = {
                        'probability': round(adjusted_prob, 4),
                        'confidence': round(ml_confidence, 1),
                        'verdict': ml_verdict,
                    }
                    print(f"   📊 ML:       {ml_verdict:15s} (prob={adjusted_prob:.3f}, conf={ml_confidence:.0f}%)")
            except Exception as e:
                print(f"   ⚠️  ML error: {e}")

        # ---- 2. Google FactCheck ----
        if self.config.get("use_factcheck") and self.components_available.get('factcheck') and self.factcheck_client:
            try:
                search_query = self._translate_for_search(title[:200])
                queries_to_try = [search_query]
                if search_query != title[:200]:
                    queries_to_try.append(title[:200])
                fc_result = None
                for query in queries_to_try:
                    fc_result = self.factcheck_client.get_aggregated_score(query)
                    if fc_result and fc_result.get('has_factcheck'):
                        break
                if fc_result and fc_result.get('has_factcheck'):
                    fc_rating = fc_result.get('average_rating', 0.5)
                    fc_count = fc_result.get('count', 0)
                    fc_prob = fc_rating
                    count_factor = min(1.0, fc_count / 3)
                    rating_extremity = abs(fc_rating - 0.5) * 2
                    fc_confidence = min(95, (count_factor * 70 + rating_extremity * 30))
                    if fc_rating >= 0.80: fc_verdict = 'TRUE'
                    elif fc_rating >= 0.60: fc_verdict = 'MOSTLY_TRUE'
                    elif fc_rating <= 0.20: fc_verdict = 'FALSE'
                    elif fc_rating <= 0.40: fc_verdict = 'MOSTLY_FALSE'
                    else: fc_verdict = 'HALF_TRUE'
                    results['factcheck'] = {
                        'probability': round(fc_prob, 4),
                        'confidence': round(fc_confidence, 1),
                        'verdict': fc_verdict,
                        'factcheck_count': fc_count,
                    }
                    print(f"   📊 FactCheck: {fc_verdict:15s} (rating={fc_rating:.3f}, count={fc_count}, conf={fc_confidence:.0f}%)")
                else:
                    print(f"   📊 FactCheck: No matching claims found")
            except Exception as e:
                print(f"   ⚠️  FactCheck error: {e}")

        # ---- 3. Web evidence for LLM ----
        llm_evidence = []
        if 'factcheck' in results and results['factcheck'].get('factcheck_count'):
            llm_evidence.append({
                "title": "FactCheck Database",
                "snippet": f"Average rating {results['factcheck'].get('probability', 0.5):.2f}",
                "url": ""
            })
        else:
            try:
                search_query = extract_keywords(title)
                if not search_query:
                    search_query = title[:150]
                web_results = search_web(search_query, max_results=5)
                self._last_web_evidence = web_results
                if web_results:
                    print(f"   🌐 Found {len(web_results)} web pages for LLM context.")
                    llm_evidence = web_results
                else:
                    print("   🌐 No web results found.")
            except Exception as e:
                print(f"   ⚠️ Web search error: {e}")
                self._last_web_evidence = []

        # ---- 4. Groq AI ----
        if self.config.get("use_groq") and self.components_available.get('groq') and self.groq_verifier:
            try:
                groq_result = self.groq_verifier.verify_with_cot(
                    claim=title[:300],
                    context=summary[:500] if summary else "",
                    evidence=llm_evidence
                )
                if groq_result:
                    groq_verdict = normalize_verdict(groq_result.get('verdict', 'UNVERIFIABLE'))
                    groq_confidence = normalize_confidence(groq_result.get('confidence', 50), "groq", "0-100")
                    groq_prob = verdict_to_probability(groq_verdict)
                    adjusted_prob = 0.5 + (groq_prob - 0.5) * (groq_confidence / 100)
                    results['groq'] = {
                        'probability': round(adjusted_prob, 4),
                        'confidence': round(groq_confidence, 1),
                        'verdict': groq_verdict,
                        'reasoning': groq_result.get('explanation', ''),
                        'consistency_score': groq_result.get('consistency_score', 0.8),
                        'is_opinion': groq_result.get('is_opinion', False),
                        'missing_context': groq_result.get('missing_context', []),
                        'key_points': groq_result.get('key_points', [])
                    }
                    print(f"   📊 Groq:     {groq_verdict:15s} (prob={adjusted_prob:.3f}, conf={groq_confidence:.0f}%)")
            except Exception as e:
                print(f"   ⚠️  Groq error: {e}")

        # ---- 5. Grok AI ----
        if self.config.get("use_grok") and self.components_available.get('grok') and self.grok_verifier:
            if 'groq' not in results or self.version == 'full':
                try:
                    grok_result = self.grok_verifier.verify(title[:300], context=summary[:300])
                    if grok_result:
                        grok_verdict = normalize_verdict(grok_result.get('verdict', 'UNVERIFIABLE'))
                        grok_confidence = normalize_confidence(grok_result.get('confidence', 50), "grok", "0-100")
                        grok_prob = verdict_to_probability(grok_verdict)
                        adjusted_prob = 0.5 + (grok_prob - 0.5) * (grok_confidence / 100)
                        results['grok'] = {
                            'probability': round(adjusted_prob, 4),
                            'confidence': round(grok_confidence, 1),
                            'verdict': grok_verdict,
                            'reasoning': grok_result.get('reasoning', ''),
                        }
                        print(f"   📊 Grok:     {grok_verdict:15s} (prob={adjusted_prob:.3f}, conf={grok_confidence:.0f}%)")
                except Exception as e:
                    print(f"   ⚠️  Grok error: {e}")

                # ---- 6. CROSS-VERIFICATION ----
        cross_verify = self._cross_verify_claim(title)
        if cross_verify['corroborating_count'] >= 1:
            results['cross_verify'] = {
                'probability': cross_verify['probability'],
                'confidence': cross_verify['confidence'],
                'verdict': 'TRUE' if cross_verify['probability'] > 0.6 else 'MOSTLY_TRUE',
                'corroborating_sources': cross_verify['sources_found'],
                'count': cross_verify['corroborating_count']
            }
            print(f"   🌐 Cross-verify: {cross_verify['corroborating_count']} trusted sources found → probability boost to {cross_verify['probability']:.2f}")
        else:
            # No trusted sources found → strong false signal
            results['cross_verify'] = {
                'probability': 0.15,
                'confidence': 75.0,
                'verdict': 'FALSE',
                'corroborating_sources': [],
                'count': 0
            }
            print(f"   🌐 Cross-verify: No trusted sources found → setting false probability to 0.15")

        return results

    def _verify_claim_unit(self, claim_text: str) -> Dict[str, Any]:
        start_time = time.time()
        combined_text = claim_text

        component_results = self._get_component_probabilities(claim_text, "", "")

        # Heuristics
        text_indicators = analyze_text_indicators(combined_text)
        heuristics_prob = 0.5
        if text_indicators.get('has_absurd_keywords'): heuristics_prob -= 0.35
        if text_indicators.get('has_conspiracy_keywords', False): heuristics_prob -= 0.25
        if text_indicators.get('half_truth_count', 0) > 2: heuristics_prob -= 0.20
        if text_indicators.get('missing_context_score', 0) > 1: heuristics_prob -= 0.15
        if text_indicators.get('has_fake_keywords'): heuristics_prob -= 0.15
        if text_indicators.get('has_sensational_words'): heuristics_prob -= 0.10
        if text_indicators.get('has_clickbait'): heuristics_prob -= 0.05
        if text_indicators.get('has_attribution'): heuristics_prob += 0.10
        if text_indicators.get('has_research'): heuristics_prob += 0.05

        if DEBUNK_PATTERN.search(combined_text.lower()):
            heuristics_prob += 0.25

        heuristics_prob = max(0.05, min(0.95, heuristics_prob))

        component_results['heuristics'] = {
            'probability': round(heuristics_prob, 4),
            'confidence': 60.0,
            'verdict': 'MOSTLY_TRUE' if heuristics_prob > 0.6 else ('MOSTLY_FALSE' if heuristics_prob < 0.4 else 'HALF_TRUE')
        }

        # Weighted ensemble
        weights = self.config.get("weights", {})
        active_weights = {}
        for comp_name, comp_data in component_results.items():
            if comp_name in weights:
                conf_factor = comp_data.get('confidence', 50) / 100
                if comp_name == 'factcheck':
                    signal_strength = abs(comp_data.get('probability', 0.5) - 0.5) * 2
                    conf_factor = max(conf_factor, signal_strength)
                if comp_name == 'groq':
                    reasoning_lower = str(comp_data.get('reasoning', '')).lower()
                    if any(fc in reasoning_lower for fc in [
                        'boom live', 'altnews', 'factly', 'vishvasnews',
                        'snopes', 'politifact', 'factcheck.org', 'newschecker'
                    ]):
                        conf_factor = min(1.5, conf_factor * 1.8)
                if comp_name == 'cross_verify':
                    conf_factor = max(conf_factor, 0.85)
                active_weights[comp_name] = weights.get(comp_name, 0.1) * conf_factor

        total_weight = sum(active_weights.values())
        normalized_weights = {k: v/total_weight for k, v in active_weights.items()} if total_weight > 0 else active_weights

        ensemble_prob = sum(
            component_results[comp_name]['probability'] * weight
            for comp_name, weight in normalized_weights.items()
            if comp_name in component_results
        )
        ensemble_prob = max(0.05, min(0.95, ensemble_prob))

        # Reasoning overrides
        reasoning_text = ""
        if 'groq' in component_results:
            reasoning_text = component_results['groq'].get('reasoning', '')
        elif 'grok' in component_results:
            reasoning_text = component_results['grok'].get('reasoning', '')
        misleading_check = self._detect_misleading_from_reasoning(reasoning_text)
        supporting_check = self._detect_supporting_from_reasoning(reasoning_text)

        if supporting_check.get('is_supporting') and supporting_check.get('confidence', 0) > 65 and ensemble_prob < 0.50:
            ensemble_prob = max(ensemble_prob, 0.55)
        if misleading_check.get('is_misleading') and misleading_check.get('confidence', 0) > 70 and ensemble_prob > 0.35:
            ensemble_prob = min(ensemble_prob, 0.25)

        # Fact-checker override
        groq_verdict = None
        groq_conf = 0
        groq_reasoning = ''
        if 'groq' in component_results:
            groq_verdict = component_results['groq'].get('verdict')
            groq_conf = component_results['groq'].get('confidence', 0)
            groq_reasoning = component_results['groq'].get('reasoning', '')
        if groq_verdict and groq_conf >= 65 and groq_verdict in ('FALSE', 'MISLEADING', 'MOSTLY_FALSE'):
            reasoning_lower = groq_reasoning.lower()
            if any(fc in reasoning_lower for fc in [
                'boom live', 'altnews', 'factly', 'vishvasnews',
                'snopes', 'politifact', 'factcheck.org', 'newschecker'
            ]):
                ensemble_prob = 0.15

        # Cross-verify override: if 2+ trusted sources found, force high real probability
        if 'cross_verify' in component_results:
            cv = component_results['cross_verify']
            if cv.get('count', 0) >= 2:
                ensemble_prob = max(ensemble_prob, 0.85)

        verdict, confidence, _ = determine_verdict(ensemble_prob)

        # Half‑truth / missing context adjustments
        if text_indicators['half_truth_count'] > 2 or text_indicators['missing_context_score'] > 1:
            if verdict in ('TRUE', 'MOSTLY_TRUE'):
                verdict = 'MISLEADING'
                confidence = min(confidence, 70)
            elif verdict == 'FALSE':
                verdict = 'MISLEADING'
                confidence = min(confidence, 75)
        if component_results.get('groq', {}).get('is_opinion'):
            verdict = 'OPINION'
            confidence = 85.0

        if groq_verdict and groq_conf >= 65 and groq_verdict in ('FALSE', 'MISLEADING', 'MOSTLY_FALSE') \
                and any(fc in groq_reasoning.lower() for fc in ['boom live', 'altnews', 'factly', 'snopes']):
            verdict = 'MISLEADING' if groq_verdict == 'MISLEADING' else 'FALSE'
            confidence = groq_conf

        # Final confidence calculation
        distance_from_neutral = abs(ensemble_prob - 0.5)
        base_confidence = distance_from_neutral * 200
        component_probs = [comp.get('probability', 0.5) for comp in component_results.values()]
        agreement_bonus = max(0, (0.3 - np.std(component_probs)) * 100) if len(component_probs) >= 2 else 0
        active_components = len(component_results)
        count_bonus = min(12, active_components * 3)
        component_penalty = max(0, (4 - active_components) * 8)

        reasoning_bonus = 0
        if supporting_check.get('is_supporting') and ensemble_prob > 0.5:
            reasoning_bonus = min(15, supporting_check.get('confidence', 0) * 0.15)
        elif misleading_check.get('is_misleading') and ensemble_prob < 0.5:
            reasoning_bonus = min(15, misleading_check.get('confidence', 0) * 0.15)

        consistency_bonus = 0
        if 'groq' in component_results:
            consistency_bonus = max(0, (component_results['groq'].get('consistency_score', 0.8) - 0.5) * 20)

        adjusted_confidence = (base_confidence + agreement_bonus + count_bonus -
                               component_penalty + reasoning_bonus + consistency_bonus)

        if verdict in ['TRUE', 'FALSE']: final_confidence = min(95, adjusted_confidence)
        elif verdict in ['MOSTLY_TRUE', 'MOSTLY_FALSE']: final_confidence = min(85, adjusted_confidence)
        elif verdict == 'HALF_TRUE': final_confidence = min(60, adjusted_confidence)
        else: final_confidence = min(50, adjusted_confidence)
        final_confidence = max(35, final_confidence)

        if groq_verdict and groq_conf >= 65 and groq_verdict in ('FALSE', 'MISLEADING', 'MOSTLY_FALSE') \
                and any(fc in groq_reasoning.lower() for fc in ['boom live', 'altnews', 'factly', 'vishvasnews', 'snopes', 'politifact', 'factcheck.org', 'newschecker']):
            final_confidence = max(final_confidence, groq_conf)

        if 'cross_verify' in component_results:
            cv_conf = component_results['cross_verify'].get('confidence', 0)
            final_confidence = max(final_confidence, cv_conf)

        explanation = groq_reasoning[:400] if groq_reasoning else f"Analysis: {verdict}"

        return {
            "verdict": verdict,
            "confidence": final_confidence,
            "explanation": explanation,
            "ensemble_prob": ensemble_prob,
            "component_results": component_results
        }

    def _build_opinion_result(self, title: str, fact_check: Dict, start_time: float, method: str = "opinion_classifier") -> Dict[str, Any]:
        confidence = fact_check.get('primary_score', 0.8) * 100
        return {
            "title": title,
            "verdict": "OPINION",
            "display_label": "Opinion",
            "category": "opinion",
            "display_class": "opinion",
            "confidence": confidence,
            "score": 0.5,
            "real_probability": 0.0,
            "fake_probability": 0.0,
            "uncertain_probability": 100.0,
            "reasoning": "This content expresses an opinion or personal viewpoint, not a verifiable factual claim.",
            "explanation": f"Classified as {fact_check['primary_label']} (confidence: {confidence:.1f}%)",
            "processing_time_ms": int((time.time() - start_time) * 1000),
            "timestamp": datetime.now().isoformat(),
            "version": self.version,
            "method": method,
            "components": {},
            "opinion_details": fact_check
        }

    def verify(self, title: str, summary: str = "", link: str = "", source: str = "", version: str = None) -> Dict[str, Any]:
        start_time = time.time()
        print(f"\n{'='*60}")
        print(f"🔍 VERIFYING: {title[:120]}")
        print(f"{'='*60}")

        combined_text = f"{title} {summary}".strip()
        fact_check = classify_fact_opinion(combined_text)
        indicators = analyze_text_indicators(combined_text)

        # ===== HARD OVERRIDE FOR TRUSTED SOURCES REPORTING VERIFIABLE NEWS =====
        source_domain = get_domain_from_url(link) if link else ''
        source_lower = source.lower() if source else ''
        combined_lower = combined_text.lower()

        is_trusted = False
        trusted_match = ''

        # 1. From URL domain
        if source_domain in TRUSTED_NEWS_DOMAINS:
            is_trusted = True
            trusted_match = source_domain
        # 2. From explicit source field (e.g., "Deccan Herald")
        elif any(domain in source_lower for domain in TRUSTED_NEWS_DOMAINS):
            is_trusted = True
            trusted_match = source_lower
        # 3. From article text (if the source name appears in title/summary)
        else:
            for domain in TRUSTED_NEWS_DOMAINS:
                domain_clean = domain.replace('.com', '').replace('.in', '')
                if domain_clean in combined_lower:
                    is_trusted = True
                    trusted_match = domain
                    break

        if is_trusted:
            if any(kw in combined_lower for kw in NEWS_REPORT_KEYWORDS):
                print(f"🛡️ TRUSTED SOURCE OVERRIDE: {trusted_match} reporting verifiable news → returning TRUE")
                # Optionally run cross-verify for explanation
                cv = self._cross_verify_claim(title)
                corroboration = ""
                if cv.get('corroborating_count', 0) > 0:
                    corroboration = f" Additionally, this story is also reported by {cv['corroborating_count']} other trusted news sources."
                return {
                    "title": title,
                    "verdict": "TRUE",
                    "display_label": "Verified",
                    "category": "verified_news",
                    "display_class": "verified",
                    "confidence": 85.0,
                    "score": 0.85,
                    "real_probability": 85.0,
                    "fake_probability": 10.0,
                    "uncertain_probability": 5.0,
                    "reasoning": f"This article is from a trusted news source ({trusted_match}) and reports verifiable events.{corroboration}",
                    "explanation": f"Based on source trustworthiness and news-report pattern. Confidence: 85%",
                    "processing_time_ms": int((time.time() - start_time) * 1000),
                    "timestamp": datetime.now().isoformat(),
                    "version": self.version,
                    "method": "trusted_source_override",
                    "components": {},
                    "opinion_details": fact_check
                }

        # Opinion early exit
        if (not fact_check['is_factual'] and
            fact_check['primary_label'] != "a verifiable factual statement" and
            fact_check.get('primary_score', 0) > 0.75 and
            not indicators.get('has_attribution') and
            not indicators.get('has_research') and
            indicators.get('word_count', 0) < 120):
            print("📢 Clearly opinion – skipping fact verification.")
            return self._build_opinion_result(title, fact_check, start_time)

        # Gentle opinion exit
        if (not fact_check['is_factual'] and
            fact_check['primary_label'] != "a verifiable factual statement" and
            not indicators.get('has_attribution') and
            not indicators.get('has_research') and
            indicators.get('half_truth_count', 0) == 0 and
            indicators.get('missing_context_score', 0) == 0):
            if not any(kw in combined_text.lower() for kw in ['according to', 'study', 'said', 'confirmed', 'official']):
                print("📢 Text is likely an opinion – skipping claim decomposition.")
                return self._build_opinion_result(title, fact_check, start_time, method="opinion_classifier (pre-decomposition)")

        # Multi-claim decomposition with aggressive dedup
        claims = extract_claims(combined_text)
        seen = set()
        temp_claims = []
        for c in claims:
            norm = " ".join(c.strip().lower().split())
            if len(norm.split()) < 5:
                continue
            if norm not in seen:
                is_substring = False
                for existing_norm in seen:
                    if norm in existing_norm or existing_norm in norm:
                        is_substring = True
                        break
                if not is_substring:
                    seen.add(norm)
                    temp_claims.append(c.strip())

        title_norm = " ".join(title.strip().lower().split())
        if len(title_norm.split()) >= 5 and title_norm not in seen:
            temp_claims.insert(0, title.strip())
            seen.add(title_norm)

        claims = deduplicate_claims(temp_claims, threshold=0.85)
        claims = sorted(claims, key=len, reverse=True)[:5]

        if len(claims) > 1:
            print(f"📋 Found {len(claims)} claims. Verifying each independently...")
            claim_unit_results = []
            seen_prefixes = {}
            for idx, claim in enumerate(claims):
                unit_result = self._verify_claim_unit(claim)
                claim_unit_results.append((claim, unit_result))
                display = claim[:120] + ('...' if len(claim) > 120 else '')
                prefix = claim[:80].strip()
                if prefix in seen_prefixes:
                    count = seen_prefixes[prefix] + 1
                    display += f" [part {count}]"
                else:
                    count = 1
                seen_prefixes[prefix] = count
                print(f"   → Claim {idx+1}: '{display}' → {unit_result['verdict']} ({unit_result['confidence']:.0f}%)")

            if not claim_unit_results:
                return self._single_claim_verification(title, summary, link, start_time)

            # All opinions?
            all_opinions = all(r['verdict'] == 'OPINION' for _, r in claim_unit_results)
            if all_opinions:
                print("📢 All decomposed claims are opinions → returning OPINION.")
                return self._build_opinion_result(title, fact_check, start_time, method="multi-claim (all opinions)")

            # Weighted aggregation
            results_only = [r for _, r in claim_unit_results]
            total_conf_sum = sum(r["confidence"] for r in results_only)
            if total_conf_sum > 0:
                weights = [r["confidence"] / total_conf_sum for r in results_only]
            else:
                weights = [1.0 / len(results_only)] * len(results_only)

            avg_prob = 0.0
            for w, r in zip(weights, results_only):
                prob = verdict_to_probability(r["verdict"])
                conf_frac = r["confidence"] / 100.0
                adjusted = prob * conf_frac + 0.5 * (1 - conf_frac)
                avg_prob += w * adjusted

            ensemble_prob = avg_prob
            verdict, final_conf, _ = determine_verdict(ensemble_prob)

            # Debunk override
            if DEBUNK_PATTERN.search(combined_text.lower()):
                if verdict not in ('TRUE', 'MOSTLY_TRUE'):
                    verdict = 'MOSTLY_TRUE'
                    final_conf = 70
                    ensemble_prob = max(ensemble_prob, 0.75)

            # Probability percentages
            if verdict in ('TRUE', 'MOSTLY_TRUE'):
                real_prob = 50 + (ensemble_prob - 0.5) * 100
                fake_prob = (1 - ensemble_prob) * 80
            elif verdict in ('FALSE', 'MOSTLY_FALSE', 'MISLEADING'):
                fake_prob = 50 + (0.5 - ensemble_prob) * 100
                real_prob = ensemble_prob * 80
            else:
                uncertain_prob = 100 - abs(ensemble_prob - 0.5) * 200
                real_prob = (100 - uncertain_prob) / 2
                fake_prob = (100 - uncertain_prob) / 2

            uncertain_prob = max(0, 100 - real_prob - fake_prob)
            total = real_prob + fake_prob + uncertain_prob
            if total > 0:
                real_prob = (real_prob / total) * 100
                fake_prob = (fake_prob / total) * 100
                uncertain_prob = (uncertain_prob / total) * 100

            explanation_parts = []
            for idx, (claim, r) in enumerate(claim_unit_results):
                explanation_parts.append(f"• Claim {idx+1}: '{claim[:100]}...'  → {r['verdict']} ({r['confidence']:.0f}%)")
            aggregated_explanation = f"Article analysed across {len(claims)} claims. " + " | ".join(explanation_parts)
            if len(set(r['verdict'] for _, r in claim_unit_results)) > 1:
                aggregated_explanation += " Note: the article contains multiple claims with different credibility."

            # Add cross-verification info
            cross_info = ""
            if claim_unit_results and 'component_results' in claim_unit_results[0][1]:
                cv = claim_unit_results[0][1]['component_results'].get('cross_verify', {})
                if cv.get('count', 0) > 0:
                    cross_info = f" Additionally, {cv['count']} trusted news sources corroborate this story."
            if is_trusted:
                cross_info = f" This article is from a trusted source ({trusted_match})."

            aggregated_explanation += cross_info

            processing_time = int((time.time() - start_time) * 1000)

            return {
                "title": title,
                "verdict": verdict,
                "display_label": get_display_label(verdict),
                "category": verdict_to_category(verdict),
                "display_class": ('verified' if verdict in ['TRUE', 'MOSTLY_TRUE'] else
                                 'fake' if verdict in ['FALSE', 'MOSTLY_FALSE', 'MISLEADING'] else
                                 'suspicious'),
                "confidence": round(final_conf, 1),
                "score": round(ensemble_prob, 3),
                "real_probability": round(real_prob, 1),
                "fake_probability": round(fake_prob, 1),
                "uncertain_probability": round(uncertain_prob, 1),
                "reasoning": aggregated_explanation[:600],
                "explanation": aggregated_explanation[:600],
                "missing_context": [],
                "processing_time_ms": processing_time,
                "timestamp": datetime.now().isoformat(),
                "version": self.version,
                "method": f"multi-claim decomposition ({len(claims)} claims)",
                "components": {},
                "opinion_details": fact_check
            }

        return self._single_claim_verification(title, summary, link, start_time)

    def _single_claim_verification(self, title: str, summary: str, link: str, start_time: float) -> Dict[str, Any]:
        combined_text = f"{title} {summary}".strip()
        fact_check = classify_fact_opinion(combined_text)

        component_results = self._get_component_probabilities(title, summary, link)

        text_indicators = analyze_text_indicators(combined_text)
        heuristics_prob = 0.5
        if text_indicators.get('has_absurd_keywords'): heuristics_prob -= 0.35
        if text_indicators.get('has_conspiracy_keywords', False): heuristics_prob -= 0.25
        if text_indicators.get('half_truth_count', 0) > 2: heuristics_prob -= 0.20
        if text_indicators.get('missing_context_score', 0) > 1: heuristics_prob -= 0.15
        if text_indicators.get('has_fake_keywords'): heuristics_prob -= 0.15
        if text_indicators.get('has_sensational_words'): heuristics_prob -= 0.10
        if text_indicators.get('has_clickbait'): heuristics_prob -= 0.05
        if text_indicators.get('has_attribution'): heuristics_prob += 0.10
        if text_indicators.get('has_research'): heuristics_prob += 0.05

        if DEBUNK_PATTERN.search(combined_text.lower()):
            heuristics_prob += 0.25

        heuristics_prob = max(0.05, min(0.95, heuristics_prob))

        component_results['heuristics'] = {
            'probability': round(heuristics_prob, 4),
            'confidence': 60.0,
            'verdict': 'MOSTLY_TRUE' if heuristics_prob > 0.6 else ('MOSTLY_FALSE' if heuristics_prob < 0.4 else 'HALF_TRUE')
        }

        weights = self.config.get("weights", {})
        active_weights = {}
        for comp_name, comp_data in component_results.items():
            if comp_name in weights:
                conf_factor = comp_data.get('confidence', 50) / 100
                if comp_name == 'factcheck':
                    signal_strength = abs(comp_data.get('probability', 0.5) - 0.5) * 2
                    conf_factor = max(conf_factor, signal_strength)
                if comp_name == 'groq':
                    reasoning_lower = str(comp_data.get('reasoning', '')).lower()
                    if any(fc in reasoning_lower for fc in [
                        'boom live', 'altnews', 'factly', 'vishvasnews',
                        'snopes', 'politifact', 'factcheck.org', 'newschecker'
                    ]):
                        conf_factor = min(1.5, conf_factor * 1.8)
                if comp_name == 'cross_verify':
                    conf_factor = max(conf_factor, 0.85)
                active_weights[comp_name] = weights.get(comp_name, 0.1) * conf_factor

        total_weight = sum(active_weights.values())
        normalized_weights = {k: v/total_weight for k, v in active_weights.items()} if total_weight > 0 else active_weights

        ensemble_prob = sum(
            component_results[comp_name]['probability'] * weight
            for comp_name, weight in normalized_weights.items()
            if comp_name in component_results
        )
        ensemble_prob = max(0.05, min(0.95, ensemble_prob))

        reasoning_text = ""
        if 'groq' in component_results:
            reasoning_text = component_results['groq'].get('reasoning', '')
        elif 'grok' in component_results:
            reasoning_text = component_results['grok'].get('reasoning', '')
        misleading_check = self._detect_misleading_from_reasoning(reasoning_text)
        supporting_check = self._detect_supporting_from_reasoning(reasoning_text)

        if supporting_check.get('is_supporting') and supporting_check.get('confidence', 0) > 65 and ensemble_prob < 0.50:
            ensemble_prob = max(ensemble_prob, 0.55)
        if misleading_check.get('is_misleading') and misleading_check.get('confidence', 0) > 70 and ensemble_prob > 0.35:
            ensemble_prob = min(ensemble_prob, 0.25)

        groq_verdict = None
        groq_conf = 0
        groq_reasoning = ''
        if 'groq' in component_results:
            groq_verdict = component_results['groq'].get('verdict')
            groq_conf = component_results['groq'].get('confidence', 0)
            groq_reasoning = component_results['groq'].get('reasoning', '')
        if groq_verdict and groq_conf >= 65 and groq_verdict in ('FALSE', 'MISLEADING', 'MOSTLY_FALSE'):
            reasoning_lower = groq_reasoning.lower()
            if any(fc in reasoning_lower for fc in [
                'boom live', 'altnews', 'factly', 'vishvasnews',
                'snopes', 'politifact', 'factcheck.org', 'newschecker'
            ]):
                ensemble_prob = 0.15

        # Cross-verify override
        if 'cross_verify' in component_results:
            cv = component_results['cross_verify']
            if cv.get('count', 0) >= 2:
                ensemble_prob = max(ensemble_prob, 0.85)

        verdict, confidence, _ = determine_verdict(ensemble_prob)

        if text_indicators['half_truth_count'] > 2 or text_indicators['missing_context_score'] > 1:
            if verdict in ('TRUE', 'MOSTLY_TRUE'):
                verdict = 'MISLEADING'
                confidence = min(confidence, 70)
            elif verdict == 'FALSE':
                verdict = 'MISLEADING'
                confidence = min(confidence, 75)
        if component_results.get('groq', {}).get('is_opinion'):
            verdict = 'OPINION'
            confidence = 85.0

        if groq_verdict and groq_conf >= 65 and groq_verdict in ('FALSE', 'MISLEADING', 'MOSTLY_FALSE') \
                and any(fc in groq_reasoning.lower() for fc in ['boom live', 'altnews', 'factly', 'vishvasnews', 'snopes', 'politifact', 'factcheck.org', 'newschecker']):
            verdict = 'MISLEADING' if groq_verdict == 'MISLEADING' else 'FALSE'
            confidence = groq_conf

        # Confidence calculation
        distance_from_neutral = abs(ensemble_prob - 0.5)
        base_confidence = distance_from_neutral * 200
        component_probs = [comp.get('probability', 0.5) for comp in component_results.values()]
        agreement_bonus = max(0, (0.3 - np.std(component_probs)) * 100) if len(component_probs) >= 2 else 0
        active_components = len(component_results)
        count_bonus = min(12, active_components * 3)
        component_penalty = max(0, (4 - active_components) * 8)

        reasoning_bonus = 0
        if supporting_check.get('is_supporting') and ensemble_prob > 0.5:
            reasoning_bonus = min(15, supporting_check.get('confidence', 0) * 0.15)
        elif misleading_check.get('is_misleading') and ensemble_prob < 0.5:
            reasoning_bonus = min(15, misleading_check.get('confidence', 0) * 0.15)

        consistency_bonus = 0
        if 'groq' in component_results:
            consistency_bonus = max(0, (component_results['groq'].get('consistency_score', 0.8) - 0.5) * 20)

        adjusted_confidence = (base_confidence + agreement_bonus + count_bonus -
                               component_penalty + reasoning_bonus + consistency_bonus)

        if verdict in ['TRUE', 'FALSE']: final_confidence = min(95, adjusted_confidence)
        elif verdict in ['MOSTLY_TRUE', 'MOSTLY_FALSE']: final_confidence = min(85, adjusted_confidence)
        elif verdict == 'HALF_TRUE': final_confidence = min(60, adjusted_confidence)
        else: final_confidence = min(50, adjusted_confidence)
        final_confidence = max(35, final_confidence)

        if groq_verdict and groq_conf >= 65 and groq_verdict in ('FALSE', 'MISLEADING', 'MOSTLY_FALSE') \
                and any(fc in groq_reasoning.lower() for fc in ['boom live', 'altnews', 'factly', 'vishvasnews', 'snopes', 'politifact', 'factcheck.org', 'newschecker']):
            final_confidence = max(final_confidence, groq_conf)

        if 'cross_verify' in component_results:
            cv_conf = component_results['cross_verify'].get('confidence', 0)
            final_confidence = max(final_confidence, cv_conf)

        is_debunk = DEBUNK_PATTERN.search(combined_text.lower())
        groq_reasoning_lower = groq_reasoning.lower() if groq_reasoning else ""
        if is_debunk and any(
            word in groq_reasoning_lower for word in [
                "supported", "accurate", "confirmed", "debunked", "correction",
                "verified", "true", "fact-check", "misrepresented", "misleadingly used"
            ]
        ):
            if verdict in ('HALF_TRUE', 'UNVERIFIABLE', 'SUSPICIOUS'):
                verdict = 'MOSTLY_TRUE'
                final_confidence = 65
            elif verdict == 'MOSTLY_TRUE':
                final_confidence = max(final_confidence, 70)
            elif verdict == 'FALSE':
                verdict = 'MOSTLY_TRUE'
                final_confidence = 65
            ensemble_prob = max(ensemble_prob, 0.65)

        source_boost = 0
        if link:
            source_cred = get_source_credibility(link)
            if source_cred >= 0.85 and text_indicators.get('has_attribution') and text_indicators.get('has_research'):
                source_boost = 20
            elif source_cred >= 0.85 and text_indicators.get('has_attribution'):
                source_boost = 12
            elif source_cred >= 0.75 and text_indicators.get('has_attribution'):
                source_boost = 6
        if source_boost > 0 and verdict in ('TRUE', 'MOSTLY_TRUE'):
            final_confidence = min(90, final_confidence + source_boost)
            if verdict == 'MOSTLY_TRUE' and final_confidence >= 70:
                verdict = 'TRUE'

        # Probability percentages
        if verdict in ['TRUE', 'MOSTLY_TRUE']:
            real_prob = 50 + (ensemble_prob - 0.5) * 100
            fake_prob = (1 - ensemble_prob) * 80
        elif verdict in ['FALSE', 'MOSTLY_FALSE', 'MISLEADING']:
            fake_prob = 50 + (0.5 - ensemble_prob) * 100
            real_prob = ensemble_prob * 80
        else:
            uncertain_prob = 100 - abs(ensemble_prob - 0.5) * 200
            real_prob = (100 - uncertain_prob) / 2
            fake_prob = (100 - uncertain_prob) / 2

        uncertain_prob = max(0, 100 - real_prob - fake_prob)
        total = real_prob + fake_prob + uncertain_prob
        if total > 0:
            real_prob, fake_prob, uncertain_prob = (real_prob/total)*100, (fake_prob/total)*100, (uncertain_prob/total)*100

        method_desc = " + ".join([name for name in ['ml','groq','grok','factcheck','cross_verify'] if name in component_results] + ["Pattern detection"])
        missing_context = component_results.get('groq', {}).get('missing_context', [])

        if groq_verdict and groq_conf >= 65 and groq_verdict in ('FALSE', 'MISLEADING', 'MOSTLY_FALSE') and any(fc in groq_reasoning.lower() for fc in ['boom live', 'altnews', 'factly', 'vishvasnews', 'snopes', 'politifact', 'factcheck.org', 'newschecker']):
            explanation = f"Based on fact-checker analysis, {groq_reasoning[:400]}"
        elif reasoning_text:
            explanation = f"Analysis based on {method_desc}. {reasoning_text[:400]}"
        else:
            desc_map = {
                'TRUE': "This claim appears to be accurate based on multiple verification methods.",
                'MOSTLY_TRUE': "This claim is mostly accurate, although some details may be missing.",
                'HALF_TRUE': "This claim is partially accurate but leaves out important context.",
                'MOSTLY_FALSE': "This claim contains significant inaccuracies.",
                'FALSE': "This claim appears to be false based on strong evidence.",
                'MISLEADING': "This claim is presented in a misleading way, check missing context."
            }
            explanation = desc_map.get(verdict, f"Analysis based on {method_desc}.")
        if missing_context:
            explanation += " Missing context: " + "; ".join(missing_context[:3])

        # Add cross-verification info
        if 'cross_verify' in component_results:
            cv = component_results['cross_verify']
            if cv.get('count', 0) > 0:
                explanation += f" Additionally, {cv['count']} trusted news sources corroborate this story."

        category = verdict_to_category(verdict)
        display_label = get_display_label(verdict)
        display_class = ('verified' if verdict in ['TRUE', 'MOSTLY_TRUE'] else
                         'fake' if verdict in ['FALSE', 'MOSTLY_FALSE', 'MISLEADING'] else
                         'suspicious')

        component_details = {}
        for comp in ['ml', 'groq', 'grok', 'factcheck', 'cross_verify']:
            if comp in component_results:
                component_details[comp] = {
                    "verdict": component_results[comp].get('verdict', 'N/A'),
                    "confidence": component_results[comp].get('confidence', 0),
                    "probability": round(component_results[comp].get('probability', 0.5), 3)
                }
            else:
                component_details[comp] = None

        response = {
            "title": title,
            "verdict": verdict,
            "display_label": display_label,
            "category": category,
            "display_class": display_class,
            "confidence": round(final_confidence, 1),
            "score": round(ensemble_prob, 3),
            "real_probability": round(real_prob, 1),
            "fake_probability": round(fake_prob, 1),
            "uncertain_probability": round(uncertain_prob, 1),
            "reasoning": explanation[:600],
            "explanation": explanation[:600],
            "missing_context": missing_context[:5],
            "processing_time_ms": int((time.time() - start_time) * 1000),
            "timestamp": datetime.now().isoformat(),
            "version": self.version,
            "method": method_desc,
            "is_misleading": misleading_check.get('is_misleading', False),
            "misleading_analysis": {
                "patterns_found": misleading_check.get('patterns_found', [])[:5],
                "severity": misleading_check.get('severity', 'none'),
                "pattern_count": misleading_check.get('pattern_count', 0)
            },
            "supporting_analysis": {
                "patterns_found": supporting_check.get('patterns_found', [])[:5],
                "pattern_count": supporting_check.get('pattern_count', 0)
            },
            "ensemble_weights": {k: round(v, 3) for k, v in normalized_weights.items()},
            "components": component_details,
            "heuristics": {"probability": round(heuristics_prob, 3)},
            "components_used_count": len(component_results),
            "confidence_breakdown": {
                "base_confidence": round(base_confidence, 1),
                "agreement_bonus": round(agreement_bonus, 1),
                "count_bonus": round(count_bonus, 1),
                "component_penalty": round(component_penalty, 1),
                "reasoning_bonus": round(reasoning_bonus, 1),
                "consistency_bonus": round(consistency_bonus, 1),
                "final_confidence": round(final_confidence, 1)
            },
            "opinion_details": fact_check
        }

        print(f"\n🏁 FINAL: {verdict} ({final_confidence:.1f}%)")
        print(f"   Real: {real_prob:.1f}% | Fake: {fake_prob:.1f}% | Uncertain: {uncertain_prob:.1f}%")
        print(f"   Components: {len(component_results)} used\n")
        return response


# Singleton
_unified_instance = None

def get_unified_verifier(version: str = "enhanced"):
    global _unified_instance
    if _unified_instance is None:
        _unified_instance = UnifiedVerifier(version)
    return _unified_instance