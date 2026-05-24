"""
Main Flask App - Unified Version (NO RAG VERSION)
Proper module loading with fallbacks for verification
Database integration with JSON fallback
"""

import os
import time
import json
import threading
import traceback
from datetime import datetime
from flask import Flask, render_template, jsonify, request, send_from_directory
from flask_cors import CORS

print("🚀 Loading RealityCheck Unified News Verifier (NO RAG VERSION)...")

# Import verdict normalizer
try:
    from verdict_utils import normalize_verdict, normalize_confidence, verdict_to_category, create_verification_response
    print("✅ Verdict utils loaded")
except ImportError:
    print("⚠️ Verdict normalizer not found, using fallback")
    def normalize_verdict(v, d='UNVERIFIABLE'):
        if not v: return d
        v_str = str(v).upper()
        if 'TRUE' in v_str or 'REAL' in v_str: return 'TRUE'
        if 'FALSE' in v_str or 'FAKE' in v_str: return 'FALSE'
        if 'MIX' in v_str: return 'MIXED'
        if 'SUSPICIOUS' in v_str: return 'SUSPICIOUS'
        return d
    
    def normalize_confidence(c, s="unknown", scale="0-100"):
        try:
            c = float(c) if c is not None else 50
            if 0 <= c <= 1:
                return c * 100 if scale == "0-100" else c
            return c if scale == "0-100" else c / 100
        except:
            return 50 if scale == "0-100" else 0.5
    
    def verdict_to_category(v):
        v_norm = normalize_verdict(v)
        mapping = {'TRUE': 'verified_news', 'FALSE': 'fake_news', 
                   'MIXED': 'suspicious', 'SUSPICIOUS': 'suspicious'}
        return mapping.get(v_norm, 'unclassified')

# Import database
try:
    from database import Database
    print("✅ Database module loaded")
except ImportError as e:
    print(f"⚠️ Database module not found: {e}")
    Database = None

# Import fetcher module
try:
    from fetcher import NewsStore
    print("✅ Successfully imported fetcher module")
except ImportError as e:
    print(f"❌ Import error: {e}")
    NewsStore = None

# Import unified verifier (NO RAG)
unified_verifier = None
try:
    from unified_verifier_no_rag import get_unified_verifier
    unified_verifier = get_unified_verifier("enhanced")
    print("✅ Unified verifier loaded (No RAG)")
except ImportError as e:
    print(f"⚠️ Unified verifier import error: {e}")

# Import verifier functions
verify_article = None
verify_batch = None
try:
    from verifier import verify_article as va, verify_batch as vb
    verify_article = va
    verify_batch = vb
    print("✅ Verifier module loaded")
except ImportError as e:
    print(f"⚠️ Verifier module import error: {e}")

# Import ML verifier
ml_verifier = None
try:
    from ml_verifier_wrapper import get_ml_verifier
    ml_verifier = get_ml_verifier()
    print("✅ ML verifier loaded")
except ImportError as e:
    print(f"⚠️ ML verifier import error: {e}")

# Import Groq verifier
groq_verifier = None
try:
    from enhanced_groq_verifier_fixed import EnhancedGroqVerifier
    groq_verifier = EnhancedGroqVerifier()
    print("✅ Groq verifier loaded")
except ImportError as e:
    print(f"⚠️ Groq verifier import error: {e}")

# Import enhanced scoring
enhanced_scorer = None
try:
    from enhanced_scoring import get_enhanced_scorer
    enhanced_scorer = get_enhanced_scorer()
    print("✅ Enhanced scoring loaded")
except ImportError as e:
    print(f"⚠️ Enhanced scoring import error: {e}")

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize database
db = None
if Database is not None:
    try:
        db = Database("realitycheck.db")
        app.config['DATABASE'] = db
        print("✅ Database initialized and connected")
    except Exception as e:
        print(f"⚠️ Database initialization failed: {e}")
else:
    print("⚠️ Database module not available, using JSON storage only")

# RSS sources
RSS_SOURCES = [
    "https://www.altnews.in/feed/",
    "https://www.boomlive.in/feed/",
    "https://factly.in/feed/",
    "https://www.newschecker.in/feed/",
    "https://www.vishvasnews.com/feed/",
    "https://www.thehindu.com/news/national/feeder/default.rss",
    "https://timesofindia.indiatimes.com/rssfeeds/-2128936835.cms",
    "https://indianexpress.com/section/india/feed/",
    "https://www.news18.com/rss/india.xml",
]

# Global NewsStore
news_store = None


# ============================================================================
# VERIFICATION HELPER FUNCTION (must be defined BEFORE initialize_news_store)
# ============================================================================

def perform_enhanced_verification(title: str, summary: str, link: str = "", source: str = "") -> dict:
    """
    Improved heuristic verification – no RAG.
    Heavily penalises suspicious patterns, pseudoscience/hoax claims,
    and caps confidence when any fake signals exist.
    NOW WITH SPECIAL HANDLING FOR FACT‑CHECKING SITES
    """
    import re
    from datetime import datetime

    combined_text = f"{title}\n\n{summary}" if summary else title
    text_lower = combined_text.lower()
    source_lower = source.lower() if source else ""
    url_lower = link.lower() if link else ""

    # ---- Credible sources ----
    CREDIBLE_SOURCES = [
        'reuters.com', 'apnews.com', 'bbc.com', 'bbc.co.uk', 'cnn.com',
        'nytimes.com', 'washingtonpost.com', 'theguardian.com', 'wsj.com',
        'bloomberg.com', 'economist.com', 'thehindu.com', 'ndtv.com',
        'news18.com', 'indianexpress.com', 'hindustantimes.com',
        'pib.gov.in', 'gov.in', 'who.int', 'un.org', 'nasa.gov',
        'nature.com', 'science.org', 'sciencedirect.com', 'pubmed.ncbi.nlm.nih.gov',
        'altnews.in', 'boomlive.in', 'factly.in', 'factcheck.org', 'snopes.com'
    ]

    # ---- Real news signals ----
    real_signals = {
        'attribution': ['according to', 'said', 'stated', 'reported', 'announced', 'confirmed', 'told'],
        'research': ['study', 'research', 'published', 'journal', 'university', 'scientists', 'researchers', 'findings'],
        'official': ['official', 'government', 'ministry', 'department', 'agency', 'spokesperson', 'authorities'],
        'data': ['percent', 'percentage', 'statistics', 'survey', 'poll', 'according to data'],
        'citation': [r'\[\d+\]', r'\(\d{4}\)', 'et al', 'doi:', 'pmid:'],
        'achievement': [
            'landed', 'launched', 'achieved', 'completed', 'discovered',
            'won', 'released', 'announced', 'confirmed', 'inaugurated'
        ],
    }

    # ---- Fake news signals (expanded) ----
    fake_signals = {
        'absurd': [
            'aliens', 'ufo', 'extraterrestrial', 'time travel', 'flat earth',
            'miracle cure', 'supernatural', 'paranormal', 'telepathy',
            'instant cure', 'cure all', 'secret cure', 'wonder drug'
        ],
        'conspiracy': [
            'deep state', 'cover-up', 'conspiracy', "they don't want you to know",
            'big pharma', 'global elite', 'new world order', 'illuminati',
            'secret society', 'hidden agenda', 'shadow government'
        ],
        'clickbait': [
            "you won't believe", 'will shock you', 'doctors hate', 'this one trick',
            'what happens next', 'will surprise you',
            'the truth about', 'what they don\'t tell you'
        ],
        'sensational': [
            'shocking', 'viral', 'exposed', 'secret', 'miracle', '100%',
            'overnight', 'instant', 'amazing', 'incredible', 'unbelievable',
            'bombshell', 'explosive', 'stunning'
        ],
        'emotional': [
            'outrage', 'furious', 'destroyed', 'slammed', 'eviscerated',
            'obliterated', 'annihilated', 'crushed', 'devastated'
        ],
        'anonymous_source': [
            'anonymous', 'unnamed source', 'sources say', 'insider claims',
            'whistleblower reveals', 'leaked document'
        ],
        'fear': [
            'warning', 'alert', 'danger', 'threat', 'emergency', 'crisis',
            'panic', 'urgent', 'deadly', 'fatal'
        ],
        'vague_attribution': [
            'experts say', 'some say', 'it is believed', 'many believe',
            'reportedly', 'allegedly', 'it is rumoured', 'it has been claimed'
        ],
        'overstatement': [
            'everyone knows', 'it is obvious', 'without a doubt',
            'definitely', 'absolutely', 'unquestionably', 'proven fact'
        ],
        'pseudoscience': [
            'days of darkness', 'complete darkness', 'earth will go dark',
            'planet alignment', 'nibiru', 'black hole', 'solar flare will hit',
            'sun will disappear', 'polar shift', 'doomsday', 'end of the world',
            'days of night', 'three days of darkness', 'earth will experience',
            'magnetic pole reversal', 'cosmic event', 'planetary alignment',
            'celestial event', 'nasa confirms darkness', 'nasa warns',
        ],
    }

    # ---- NEW: Debunk / correction language (fact‑checkers use these) ----
    DEBUNK_PATTERNS = re.compile(
        r"\b(debunk|fact[\s-]?check|false claim|misleading|hoax|"
        r"old video|not true|fake video|manipulated|exposed as fake)\b",
        re.IGNORECASE
    )

    # ---- Source credibility determination ----
    is_credible_source = False
    is_suspicious_source = False

    for cred_src in CREDIBLE_SOURCES:
        if cred_src in source_lower or cred_src in url_lower:
            is_credible_source = True
            break

    if '.gov' in url_lower or '.edu' in url_lower:
        is_credible_source = True

    suspicious_domains = ['conspiracy', 'truth', 'exposed', 'leaks', 'anonymous',
                         'viral', 'clickbait', 'sensational', 'rumor', 'hoax', 'alien']
    for susp in suspicious_domains:
        if susp in source_lower or susp in url_lower:
            is_suspicious_source = True
            break

    # ---- SPECIAL RULE: fact‑checkers are always right ----
    if is_credible_source and DEBUNK_PATTERNS.search(combined_text):
        # This is a fact‑check / correction from a trusted publisher
        return {
            'verdict': 'TRUE',
            'display_label': 'Verified',
            'confidence': 90.0,
            'score': 0.9,
            'real_signals': 5,
            'fake_signals': 0,
            'is_credible_source': True,
            'is_suspicious_source': False,
            'real_indicators_found': ['credible_factcheck_source'],
            'fake_indicators_found': [],
            'reasoning': 'Article is from a trusted fact‑checking publisher.',
            'explanation': 'This is from a known fact‑checking organisation and appears to be a correction/debunk.',
            'method': 'Heuristic Analysis (fact‑check override)',
            'timestamp': datetime.now().isoformat(),
            'text_analysis': {
                'real_indicators': 5,
                'fake_indicators': 0,
                'has_attribution': True,
                'has_research': False,
                'has_sensational': False,
                'has_conspiracy': False,
                'has_absurd': False,
                'exclamation_count': 0,
                'question_count': 0,
                'word_count': len(combined_text.split()),
                'caps_ratio': 0.0
            }
        }

    # ---- Weighted signal counting (regular flow) ----
    real_count = 0
    fake_count = 0
    real_indicators_found = []
    fake_indicators_found = []

    has_source = bool(link.strip()) or bool(source.strip())
    attribution_weight_multiplier = 1.0 if has_source else 0.5

    # Count real signals
    for category, patterns in real_signals.items():
        for pattern in patterns:
            if pattern in text_lower:
                if category == 'attribution':
                    weight = int(3 * attribution_weight_multiplier)
                elif category in ('citation',):
                    weight = 3
                elif category in ('research', 'official', 'achievement'):
                    weight = 2
                else:
                    weight = 1
                real_count += weight
                real_indicators_found.append(f"{category}: {pattern}")

    # Count fake signals
    for category, patterns in fake_signals.items():
        for pattern in patterns:
            if pattern in text_lower:
                if category in ('absurd', 'conspiracy', 'pseudoscience'):
                    weight = 10
                elif category in ('clickbait', 'emotional', 'fear'):
                    weight = 6
                elif category == 'anonymous_source':
                    weight = 5
                elif category == 'sensational':
                    weight = 5
                elif category == 'overstatement':
                    weight = 4
                else:
                    weight = 3
                fake_count += weight
                fake_indicators_found.append(f"{category}: {pattern}")

    # Source boost
    source_boost = 5 if is_credible_source else 0
    real_count += source_boost
    if is_suspicious_source:
        fake_count += 10
        fake_indicators_found.append("Suspicious domain")

    # Quality checks
    quote_count = combined_text.count('"') + combined_text.count("'")
    if quote_count >= 3:
        real_count += 2

    word_count = len(combined_text.split())
    if word_count > 150:
        real_count += 1
    if word_count > 300:
        real_count += 1

    exclamation_count = combined_text.count('!')
    if exclamation_count > 2:
        fake_count += 4
    if exclamation_count > 5:
        fake_count += 6

    question_count = combined_text.count('?')
    if question_count > 3:
        fake_count += 3

    caps_ratio = sum(1 for c in combined_text[:200] if c.isupper()) / max(1, len(combined_text[:200]))
    if caps_ratio > 0.3:
        fake_count += 4

    # ---- Verdict determination ----
    has_absurd = any(p in text_lower for p in fake_signals['absurd'])
    has_conspiracy = any(p in text_lower for p in fake_signals['conspiracy'])
    has_pseudoscience = any(p in text_lower for p in fake_signals['pseudoscience'])

    if has_absurd or has_conspiracy or has_pseudoscience:
        verdict = "FALSE"
        display_verdict = "Misleading"
        confidence = 95
        if has_pseudoscience:
            explanation = "This claim matches a known pseudoscience/hoax pattern. Strong indicator of misinformation."
        else:
            explanation = "Contains " + ("extraordinary/unproven claims" if has_absurd else "conspiracy theory elements") + ". Strong indicator of misinformation."

    elif is_suspicious_source:
        verdict = "SUSPICIOUS"
        display_verdict = "Suspicious"
        confidence = 75
        explanation = "Source is known to be unreliable or suspicious."

    elif real_count == 0 and fake_count == 0:
        verdict = "UNVERIFIABLE"
        display_verdict = "Unverified"
        confidence = 45
        explanation = "Insufficient information to verify this content."

    elif real_count > fake_count:
        if fake_count > 0:
            if real_count - fake_count <= 2:
                verdict = "SUSPICIOUS"
                display_verdict = "Suspicious"
                confidence = min(60, 45 + (real_count - fake_count) * 5)
                explanation = "Contains both credible and suspicious signals."
            else:
                verdict = "LIKELY_TRUE"
                display_verdict = "Likely True"
                confidence = min(60, 50 + (real_count - fake_count) * 3)
                explanation = "Some credibility signals found, but suspicious patterns are also present."
        else:
            if real_count >= 3 or is_credible_source:
                verdict = "TRUE"
                display_verdict = "Verified"
                confidence = min(85, 65 + real_count * 5)
                explanation = "This appears to be reliable news."
            else:
                verdict = "LIKELY_TRUE"
                display_verdict = "Likely True"
                confidence = min(65, 50 + real_count * 5)
                explanation = "This appears to be likely true, but further verification is recommended."

    elif fake_count > real_count:
        if fake_count >= real_count + 5:
            verdict = "FALSE"
            display_verdict = "Misleading"
            confidence = min(95, 70 + fake_count * 2)
            explanation = "This shows very strong signs of misinformation."
        elif fake_count >= real_count + 2:
            verdict = "LIKELY_FALSE"
            display_verdict = "Likely Misleading"
            confidence = min(85, 60 + fake_count * 2)
            explanation = "This shows signs of potential misinformation."
        else:
            verdict = "SUSPICIOUS"
            display_verdict = "Suspicious"
            confidence = min(70, 50 + fake_count * 3)
            explanation = "Contains suspicious patterns. Verify with trusted sources."

    else:   # equal counts
        verdict = "SUSPICIOUS"
        display_verdict = "Suspicious"
        confidence = 55
        explanation = "Mixed signals – cannot determine trustworthiness."

    # Post‑processing: if any fake indicators exist, never return plain "TRUE"
    if fake_count > 0 and verdict == "TRUE":
        verdict = "LIKELY_TRUE"
        display_verdict = "Likely True"
        confidence = min(60, confidence)

    # Build final explanation text
    if real_indicators_found and fake_count == 0:
        explanation += f" Found {real_count} credibility indicators."
        if is_credible_source:
            explanation += " from credible source"
    if fake_indicators_found:
        explanation += f" Found {fake_count} suspicious patterns."
        if is_suspicious_source:
            explanation += " from suspicious source"

    if verdict in ('FALSE', 'LIKELY_FALSE'):
        explanation += " ⚠️ Verify with trusted sources before sharing."
    elif verdict == 'SUSPICIOUS':
        explanation += " ⚠️ Exercise caution. Verify from multiple reliable sources."

    return {
        'verdict': verdict,
        'display_label': display_verdict,
        'confidence': round(confidence, 1),
        'score': confidence / 100.0,
        'real_signals': real_count,
        'fake_signals': fake_count,
        'is_credible_source': is_credible_source,
        'is_suspicious_source': is_suspicious_source,
        'real_indicators_found': real_indicators_found,
        'fake_indicators_found': fake_indicators_found,
        'reasoning': explanation,
        'explanation': explanation,
        'method': 'Heuristic Analysis',
        'timestamp': datetime.now().isoformat(),
        'text_analysis': {
            'real_indicators': real_count,
            'fake_indicators': fake_count,
            'has_attribution': any(p in text_lower for p in real_signals.get('attribution', [])),
            'has_research': any(p in text_lower for p in real_signals.get('research', [])),
            'has_sensational': any(p in text_lower for p in fake_signals.get('sensational', [])),
            'has_conspiracy': has_conspiracy,
            'has_absurd': has_absurd,
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'word_count': word_count,
            'caps_ratio': caps_ratio
        }
    }


# ============================================================================
# NEWS STORE INITIALIZATION
# ============================================================================

def initialize_news_store():
    global news_store
    if NewsStore is None:
        print("⚠️ NewsStore not available, using demo mode")
        return
    
    try:
        print("📦 INITIALIZING NEWS STORE")
        news_store = NewsStore(
            RSS_SOURCES,
            max_articles=1000,
            use_db=(db is not None),
            verifier_func=perform_enhanced_verification   # <-- now safe to use
        )
        print(f"📂 Loaded {len(news_store.latest())} cached articles")

        def background_fetch():
            try:
                news_store.fetch_once()
                print(f"✅ Background fetch complete ({len(news_store.latest())} total)")
            except Exception as e:
                print(f"⚠️ Background fetch error: {e}")

        threading.Thread(target=background_fetch, daemon=True).start()

    except Exception as e:
        print(f"❌ Error initializing NewsStore: {e}")

initialize_news_store()


# -------------------------------
# Routes (NO RAG VERSION)
# -------------------------------

@app.route('/')
def home():
    try:
        return render_template('index.html')
    except Exception as e:
        return f"<h1>Error loading template: {e}</h1>", 500


@app.route('/api/latest')
def get_latest():
    """Get latest articles - Database primary, NewsStore fallback, Demo last resort"""
    try:
        limit = request.args.get('limit', 100, type=int)
        
        if db:
            try:
                articles = db.get_latest_articles(limit)
                if articles:
                    return jsonify(articles)
            except Exception as e:
                print(f"⚠️ Database fetch failed: {e}")
        
        if news_store:
            articles = news_store.latest(limit)
            if articles:
                return jsonify(articles)
        
        return jsonify(get_demo_articles())
        
    except Exception as e:
        return jsonify({"error": str(e), "articles": get_demo_articles()}), 500


@app.route('/api/fake_news')
def get_fake_news():
    """Get fake/misleading news articles"""
    try:
        limit = request.args.get('limit', 50, type=int)
        
        if db:
            try:
                articles = db.get_articles_by_category('fake_news', limit)
                if articles:
                    return jsonify(articles)
            except Exception as e:
                print(f"⚠️ Database fetch failed: {e}")
        
        if news_store:
            articles = news_store.get_fake_news(limit)
            return jsonify(articles)
        
        articles = [a for a in get_demo_articles() if a.get('category') == 'fake_news']
        return jsonify(articles[:limit])
        
    except Exception as e:
        return jsonify({"error": str(e), "articles": []}), 500


@app.route('/api/verified_news')
def get_verified_news():
    """Get verified news articles"""
    try:
        limit = request.args.get('limit', 50, type=int)
        
        if db:
            try:
                articles = db.get_articles_by_category('verified_news', limit)
                if articles:
                    return jsonify(articles)
            except Exception as e:
                print(f"⚠️ Database fetch failed: {e}")
        
        if news_store:
            articles = news_store.get_verified_news(limit)
            return jsonify(articles)
        
        articles = [a for a in get_demo_articles() if a.get('category') == 'verified_news']
        return jsonify(articles[:limit])
        
    except Exception as e:
        return jsonify({"error": str(e), "articles": []}), 500


@app.route('/api/suspicious_news')
def get_suspicious_news():
    """Get suspicious news articles"""
    try:
        limit = request.args.get('limit', 50, type=int)
        
        if db:
            try:
                articles = db.get_articles_by_category('suspicious', limit)
                if articles:
                    return jsonify(articles)
            except Exception as e:
                print(f"⚠️ Database fetch failed: {e}")
        
        if news_store:
            articles = news_store.get_suspicious_news(limit)
            return jsonify(articles)
        
        articles = [a for a in get_demo_articles() if a.get('category') == 'suspicious']
        return jsonify(articles[:limit])
        
    except Exception as e:
        return jsonify({"error": str(e), "articles": []}), 500


@app.route('/api/verify', methods=['POST'])
def verify_news():
    """Main verification endpoint - USING ENSEMBLE (NO RAG)"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400

        title = data.get('title', data.get('headline', '')).strip()
        summary = data.get('summary', data.get('content', '')).strip()
        link = data.get('link', data.get('url', '')).strip()
        source = data.get('source', '').strip()

        if not title:
            return jsonify({'error': 'Title is required'}), 400

        try:
            from unified_verifier_no_rag import get_unified_verifier
            unified_vf = get_unified_verifier("enhanced")
            
            if unified_vf:
                result = unified_vf.verify(
                    title=title,
                    summary=summary,
                    link=link
                )
                
                result['source'] = source
                result['link'] = link
                
                return jsonify(result)
        except Exception as e:
            print(f"⚠️ Unified verifier failed, using heuristic: {e}")
        
        fallback_result = perform_enhanced_verification(title, summary, link, source)
        return jsonify(fallback_result)
        
    except Exception as e:
        print(f"❌ Error in /api/verify: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats')
def get_stats():
    """Get system statistics"""
    try:
        if db:
            try:
                stats = db.get_stats()
                stats['timestamp'] = time.time()
                stats['verifier'] = 'enhanced' if (ml_verifier or groq_verifier) else 'heuristic'
                stats['modules_available'] = {
                    'ml': ml_verifier is not None,
                    'groq': groq_verifier is not None and (groq_verifier.client is not None if groq_verifier else False),
                    'unified': unified_verifier is not None,
                    'enhanced_scorer': enhanced_scorer is not None,
                    'database': db is not None
                }
                return jsonify(stats)
            except Exception as e:
                print(f"⚠️ Database stats failed: {e}")
        
        if news_store:
            articles = news_store.latest()
            stats = {
                'total_articles': len(articles),
                'fake_news': len(news_store.get_fake_news()),
                'verified_news': len(news_store.get_verified_news()),
                'suspicious': len(news_store.get_suspicious_news()),
                'unclassified': len(articles) - len(news_store.get_fake_news()) - len(news_store.get_verified_news()) - len(news_store.get_suspicious_news()),
                'timestamp': time.time(),
                'verifier': 'enhanced' if (ml_verifier or groq_verifier) else 'heuristic',
                'modules_available': {
                    'ml': ml_verifier is not None,
                    'groq': groq_verifier is not None and (groq_verifier.client is not None if groq_verifier else False),
                    'unified': unified_verifier is not None,
                    'enhanced_scorer': enhanced_scorer is not None,
                    'database': db is not None
                }
            }
            return jsonify(stats)
        
        demo = get_demo_articles()
        stats = {
            'total_articles': len(demo),
            'fake_news': len([a for a in demo if a.get('category') == 'fake_news']),
            'verified_news': len([a for a in demo if a.get('category') == 'verified_news']),
            'suspicious': len([a for a in demo if a.get('category') == 'suspicious']),
            'unclassified': len([a for a in demo if a.get('category') == 'unclassified']),
            'timestamp': time.time(),
            'verifier': 'demo',
            'modules_available': {
                'ml': ml_verifier is not None,
                'groq': groq_verifier is not None and (groq_verifier.client is not None if groq_verifier else False),
                'unified': unified_verifier is not None,
                'enhanced_scorer': enhanced_scorer is not None,
                'database': db is not None
            }
        }
        return jsonify(stats)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    try:
        modules_status = {
            'ml_verifier': ml_verifier is not None,
            'groq_verifier': groq_verifier is not None and (groq_verifier.client is not None if groq_verifier else False),
            'unified_verifier': unified_verifier is not None,
            'enhanced_scorer': enhanced_scorer is not None,
            'news_store': news_store is not None,
            'database': db is not None
        }
        
        article_count = 0
        if db:
            try:
                stats = db.get_stats()
                article_count = stats.get('total_articles', 0)
            except:
                pass
        if article_count == 0 and news_store:
            article_count = len(news_store.latest())
        if article_count == 0:
            article_count = len(get_demo_articles())
        
        return jsonify({
            'status': 'healthy',
            'articles': article_count,
            'verifier': 'enhanced' if any(modules_status.values()) else 'heuristic',
            'modules': modules_status,
            'timestamp': time.time()
        })
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)}), 500


@app.route('/api/versions', methods=['GET'])
def get_versions():
    return jsonify({
        'versions': ['heuristic', 'ml', 'groq', 'enhanced'],
        'current': 'enhanced' if (ml_verifier or groq_verifier) else 'heuristic',
        'modules': {
            'ml': ml_verifier is not None,
            'groq': groq_verifier is not None and (groq_verifier.client is not None if groq_verifier else False),
            'unified': unified_verifier is not None,
            'scorer': enhanced_scorer is not None,
            'database': db is not None
        }
    })


# -------------------------------
# Demo Data (Fallback)
# -------------------------------

def get_demo_articles():
    """Return demo articles when backend is unavailable"""
    return [
        {
            'id': 'demo_1',
            'title': 'Study Shows Regular Exercise Improves Mental Health',
            'summary': 'A comprehensive study confirms that regular physical activity significantly reduces symptoms of depression and anxiety.',
            'source': 'https://medicalnews.com/study',
            'source_name': 'Medical News',
            'category': 'verified_news',
            'classification_method': 'domain',
            'published': datetime.now().isoformat(),
            'word_count': 150,
            'link': '#',
            'domain': 'medicalnews.com',
            'confidence': 85,
            'score': 0.85,
            'verdict': 'TRUE'
        },
        {
            'id': 'demo_2',
            'title': 'BREAKING: Miracle Cure for All Diseases Discovered',
            'summary': 'A secret research team claims to have found a universal cure. Experts urge caution.',
            'source': 'https://sensationalnews.com/miracle-cure',
            'source_name': 'Sensational News',
            'category': 'suspicious',
            'classification_method': 'sensational_language',
            'published': datetime.now().isoformat(),
            'word_count': 120,
            'link': '#',
            'domain': 'sensationalnews.com',
            'confidence': 30,
            'score': 0.3,
            'verdict': 'SUSPICIOUS'
        },
        {
            'id': 'demo_3',
            'title': 'COVID Vaccines Contain Microchips for Tracking',
            'summary': 'Anonymous source claims COVID-19 vaccines contain tracking microchips.',
            'source': 'https://conspiracyhub.com/vaccine-microchips',
            'source_name': 'Conspiracy Hub',
            'category': 'fake_news',
            'classification_method': 'keywords',
            'published': datetime.now().isoformat(),
            'word_count': 180,
            'link': '#',
            'domain': 'conspiracyhub.com',
            'confidence': 15,
            'score': 0.15,
            'verdict': 'FALSE'
        },
        {
            'id': 'demo_4',
            'title': 'New Climate Policy Aims to Reduce Emissions by 50%',
            'summary': 'Government announces ambitious new climate targets.',
            'source': 'https://news18.com/climate-policy',
            'source_name': 'News18',
            'category': 'verified_news',
            'classification_method': 'domain',
            'published': datetime.now().isoformat(),
            'word_count': 200,
            'link': '#',
            'domain': 'news18.com',
            'confidence': 90,
            'score': 0.9,
            'verdict': 'TRUE'
        },
        {
            'id': 'demo_5',
            'title': 'Aliens Spotted Near Area 51, Witnesses Claim',
            'summary': 'Multiple witnesses report seeing unusual lights and craft near the secretive military base.',
            'source': 'https://alien-truth.com/area51-sighting',
            'source_name': 'Alien Truth',
            'category': 'fake_news',
            'classification_method': 'keywords',
            'published': datetime.now().isoformat(),
            'word_count': 250,
            'link': '#',
            'domain': 'alien-truth.com',
            'confidence': 20,
            'score': 0.2,
            'verdict': 'FALSE'
        }
    ]


# -------------------------------
# Error Handlers
# -------------------------------

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500


# -------------------------------
# Startup
# -------------------------------

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    
    print(f"\n{'='*60}")
    print("🌐 REALITYCHECK UNIFIED VERIFIER (NO RAG)") 
    print(f"{'='*60}")
    print(f"Server starting on http://localhost:{port}")
    print("\n📡 Module Status:")
    print(f"   Database:      {'✅' if db else '❌'} Connected")
    print(f"   ML Verifier:   {'✅' if ml_verifier else '❌'} Available")
    print(f"   Groq Verifier: {'✅' if (groq_verifier and groq_verifier.client) else '❌'} Available")
    print(f"   Unified Verifier: {'✅' if unified_verifier else '❌'} Available")
    print(f"   Enhanced Scorer:  {'✅' if enhanced_scorer else '❌'} Available")
    print(f"   News Store:    {'✅' if news_store else '⚠️'} {'Demo Mode' if not news_store else 'Active'}")
    print(f"{'='*60}")
    
    app.run(debug=True, host='127.0.0.1', port=port, threaded=True, use_reloader=False)