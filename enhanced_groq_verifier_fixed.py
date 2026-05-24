"""
Enhanced Groq Verifier - Real API Integration (Fixed)
Uses Groq's LLM for chain‑of‑thought fact‑checking.
Fallback to heuristic if API key missing or call fails.
"""

import os
import json
import re
from typing import Dict, Any, List, Optional
from datetime import datetime

# Try to import groq – used for calling the API
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    print("⚠️ groq package not installed. Install with: pip install groq")
    print("   Enhanced Groq Verifier will use heuristic fallback only.")


class EnhancedGroqVerifier:
    """
    Enhanced Groq Verifier with chain‑of‑thought reasoning.
    Falls back to a lightweight heuristic when the API is unreachable.
    """

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        self.model = model
        self.client = None

        api_key = os.getenv("GROQ_API_KEY")
        if api_key and GROQ_AVAILABLE:
            try:
                self.client = Groq(api_key=api_key)
                print(f"✅ Groq AI verifier ready (model: {self.model})")
            except Exception as e:
                print(f"⚠️ Failed to initialise Groq client: {e}")
        else:
            if not api_key:
                print("⚠️ GROQ_API_KEY not set – using heuristic fallback for Groq step.")
            elif not GROQ_AVAILABLE:
                print("⚠️ Groq package not installed – using heuristic fallback.")

    # ------------------------------------------------------------------
    # Main verification method – exactly the signature used by unified verifier
    # ------------------------------------------------------------------
    def verify_with_cot(
        self,
        claim: str,
        context: str = "",
        evidence: List[Dict] = None
    ) -> Dict[str, Any]:
        """
        Analyse a claim with chain‑of‑thought reasoning.

        Args:
            claim: The claim to verify.
            context: Additional background (e.g. article summary).
            evidence: Optional list of dicts with {'title', 'snippet', 'url'}

        Returns:
            A dict with keys:
                verdict (str)
                confidence (float, 0-100)
                explanation (str)
                consistency_score (float)
                is_opinion (bool)
                missing_context (list)
                key_points (list)
        """
        if not self.client:
            return self._heuristic_fallback(claim)

        prompt = self._build_prompt(claim, context, evidence)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise fact‑checking assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            raw = response.choices[0].message.content
            return self._parse_llm_output(raw)
        except Exception as e:
            print(f"⚠️ Groq API call failed: {e}")
            return self._heuristic_fallback(claim)

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    def _build_prompt(self, claim: str, context: str, evidence: List[Dict]) -> str:
        evidence_text = ""
        if evidence:
            evidence_lines = [
                f"- {item.get('title','No title')} : {item.get('snippet','')[:200]}"
                for item in evidence[:5]
            ]
            evidence_text = "**Search evidence:**\n" + "\n".join(evidence_lines)

        return f"""
You are a news‑fact‑checker. Analyse the following claim step by step.

**Claim:** {claim[:500]}
**Context:** {context[:500] if context else "None"}
{evidence_text}

Follow this structure:

1. Identify factual assertions in the claim.
2. Cross‑check with available evidence and general knowledge.
3. Note any missing context or half‑truths.
4. Determine a final verdict and a confidence percentage (0‑100).

At the end, output a JSON object with these keys:
- "verdict": one of "TRUE", "MOSTLY_TRUE", "HALF_TRUE", "MOSTLY_FALSE", "FALSE", "MISLEADING", "OPINION", "UNVERIFIABLE"
- "confidence": number 0‑100
- "explanation": short text (1‑3 sentences)
- "is_opinion": boolean
- "missing_context": list of strings
- "key_points": list of strings (main reasons for verdict)

Reply ONLY with valid JSON (no markdown, no code fences).
"""

    # ------------------------------------------------------------------
    # Robust output parser
    # ------------------------------------------------------------------
    def _parse_llm_output(self, raw: str) -> Dict[str, Any]:
        # Try to extract JSON from the response (may contain markdown fences)
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return self._normalise_parsed(data)
            except json.JSONDecodeError:
                pass

        # If JSON parse fails, attempt a line‑by‑line heuristic extraction
        return self._emergency_parse(raw)

    def _normalise_parsed(self, data: dict) -> Dict[str, Any]:
        # Ensure expected fields exist
        verdict = data.get("verdict", "UNVERIFIABLE").upper()
        confidence = float(data.get("confidence", 50))
        # clamp confidence
        confidence = max(0, min(100, confidence))
        explanation = data.get("explanation", "No explanation provided.")
        is_opinion = bool(data.get("is_opinion", False))
        missing_context = data.get("missing_context", [])
        if not isinstance(missing_context, list):
            missing_context = [missing_context]
        key_points = data.get("key_points", [])
        if not isinstance(key_points, list):
            key_points = [key_points]

        # Normalize verdict using the central verdict utility
        from verdict_utils import normalize_verdict
        verdict = normalize_verdict(verdict, "UNVERIFIABLE")

        return {
            "verdict": verdict,
            "confidence": confidence,
            "explanation": explanation,
            "consistency_score": 0.85,  # default, can be refined later
            "is_opinion": is_opinion,
            "missing_context": missing_context,
            "key_points": key_points
        }

    def _emergency_parse(self, raw: str) -> Dict[str, Any]:
        """Fallback parser if the LLM didn't return valid JSON."""
        raw_lower = raw.lower()
        # Simple keyword based verdict detection
        verdict = "UNVERIFIABLE"
        confidence = 50

        if "completely true" in raw_lower or "certainly true" in raw_lower:
            verdict, confidence = "TRUE", 85
        elif "likely true" in raw_lower or "mostly true" in raw_lower:
            verdict, confidence = "MOSTLY_TRUE", 75
        elif "half true" in raw_lower:
            verdict, confidence = "HALF_TRUE", 60
        elif "mostly false" in raw_lower or "probably false" in raw_lower:
            verdict, confidence = "MOSTLY_FALSE", 70
        elif "completely false" in raw_lower or "false" in raw_lower:
            verdict, confidence = "FALSE", 85
        elif "misleading" in raw_lower:
            verdict, confidence = "MISLEADING", 75
        elif "opinion" in raw_lower:
            verdict, confidence, is_opinion = "OPINION", 85, True

        explanation = raw[:300].strip()
        return {
            "verdict": verdict,
            "confidence": confidence,
            "explanation": explanation,
            "consistency_score": 0.7,
            "is_opinion": "opinion" in raw_lower,
            "missing_context": [],
            "key_points": ["Emergency parse – LLM format invalid"]
        }

    # ------------------------------------------------------------------
    # Heuristic fallback – lightweight check when API is unavailable
    # ------------------------------------------------------------------
    def _heuristic_fallback(self, claim: str) -> Dict[str, Any]:
        """Simple keyword / pattern based analysis."""
        claim_lower = claim.lower()

        false_indicators = [
            "alien", "miracle cure", "conspiracy", "illuminati",
            "100% effective", "government cover‑up", "you won't believe"
        ]
        true_indicators = [
            "according to", "study", "official", "confirmed",
            "researchers", "published", "data shows"
        ]

        false_score = sum(1 for w in false_indicators if w in claim_lower)
        true_score = sum(1 for w in true_indicators if w in claim_lower)

        if false_score > true_score and false_score >= 2:
            verdict, confidence = "FALSE", min(85, 40 + false_score * 15)
            explanation = "Heuristic fallback: multiple suspicious keywords found."
        elif true_score > false_score and true_score >= 2:
            verdict, confidence = "MOSTLY_TRUE", min(75, 40 + true_score * 15)
            explanation = "Heuristic fallback: appears to contain verified‑sounding language."
        else:
            verdict, confidence = "UNVERIFIABLE", 50
            explanation = "Heuristic fallback: insufficient signal to decide."

        return {
            "verdict": verdict,
            "confidence": confidence,
            "explanation": explanation,
            "consistency_score": 0.6,
            "is_opinion": False,
            "missing_context": [],
            "key_points": ["Heuristic fallback – Groq API not available"]
        }