"""
Configuration for Unified Verifier
"""

class Config:
    # API Timeouts
    GOOGLE_FACTCHECK_TIMEOUT = 10
    GROK_TIMEOUT = 30
    GROQ_TIMEOUT = 20
    RAG_TIMEOUT = 5
    
    # Component weights (can be adjusted per version) - NO RAG
    WEIGHTS = {
        "full": {
            "ml": 0.30,
            "llm": 0.35,
            "factcheck": 0.25,
            "heuristics": 0.10
        },
        "fast": {
            "factcheck": 0.70,
            "ml": 0.20,
            "heuristics": 0.10
        },
        "enhanced": {
            "ml": 0.30,
            "llm": 0.35,
            "factcheck": 0.20,
            "heuristics": 0.15
        }
    }
    
    # FactCheck settings
    FACTCHECK_MAX_RESULTS = 10
    FACTCHECK_MAX_AGE_DAYS = 365
    
    # LLM settings
    GROK_MODEL = "grok-beta"
    GROQ_MODEL = "mixtral-8x7b-32768"
    LLM_TEMPERATURE = 0.1