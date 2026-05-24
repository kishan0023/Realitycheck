"""
Google FactCheck Tools API Integration
"""
import os
import requests
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime

@dataclass
class FactCheckResult:
    claim: str
    rating: str
    publisher: str
    url: str
    claim_date: Optional[str]
    claim_reviewed: str
    confidence: float

class GoogleFactCheckAPI:
    """Google FactCheck Tools API client"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("GOOGLE_FACTCHECK_API_KEY")
        self.base_url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
        self.session = requests.Session()
        
    def search_claims(self, query: str, max_results: int = 5, 
                     language_code: str = "en") -> List[FactCheckResult]:
        """
        Search for fact-checked claims
        
        Args:
            query: Claim text to search
            max_results: Maximum number of results
            language_code: Language code (en, hi, etc.)
        
        Returns:
            List of FactCheckResult objects
        """
        if not self.api_key:
            print("⚠️ Google FactCheck API key not found")
            return []
        
        params = {
            "key": self.api_key,
            "query": query,
            "languageCode": language_code,
            "maxAgeDays": 365,  # Last year
            "pageSize": max_results
        }
        
        try:
            response = self.session.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for claim in data.get("claims", []):
                # Get the first claim review
                if claim.get("claimReview"):
                    review = claim["claimReview"][0]
                    
                    # Calculate confidence based on publisher reputation
                    publisher = review.get("publisher", {}).get("name", "Unknown")
                    publisher_score = self._get_publisher_score(publisher)
                    
                    # Parse rating text
                    rating_text = review.get("textualRating", "").lower()
                    rating_score = self._parse_rating(rating_text)
                    
                    result = FactCheckResult(
                        claim=claim.get("text", ""),
                        rating=rating_text,
                        publisher=publisher,
                        url=review.get("url", ""),
                        claim_date=claim.get("claimDate"),
                        claim_reviewed=review.get("title", ""),
                        confidence=publisher_score * rating_score
                    )
                    results.append(result)
            
            return results
            
        except Exception as e:
            print(f"⚠️ Google FactCheck API error: {e}")
            return []
    
    def _get_publisher_score(self, publisher: str) -> float:
        """Get credibility score for fact-check publisher"""
        publisher_scores = {
            "AFP Fact Check": 0.95,
            "Reuters Fact Check": 0.95,
            "AP News": 0.94,
            "FactCheck.org": 0.93,
            "PolitiFact": 0.92,
            "Snopes": 0.91,
            "BOOM": 0.88,
            "Alt News": 0.87,
            "Vishvas News": 0.85,
            "Factly": 0.84
        }
        
        for key, score in publisher_scores.items():
            if key.lower() in publisher.lower():
                return score
        
        return 0.7  # Default score for unknown publishers
    
    def _parse_rating(self, rating_text: str) -> float:
        """Convert rating text to numerical score"""
        rating_map = {
            "true": 1.0,
            "mostly true": 0.8,
            "half true": 0.5,
            "mostly false": 0.2,
            "false": 0.0,
            "misleading": 0.3,
            "unfounded": 0.1,
            "correct": 1.0,
            "incorrect": 0.0,
            "verified": 1.0,
            "unverified": 0.5
        }
        
        rating_lower = rating_text.lower()
        for key, value in rating_map.items():
            if key in rating_lower:
                return value
        
        # Try to extract numeric rating
        import re
        numbers = re.findall(r'\d+\.?\d*', rating_text)
        if numbers:
            num = float(numbers[0])
            if 0 <= num <= 1:
                return num
            elif 1 < num <= 5:  # Convert 1-5 scale to 0-1
                return (num - 1) / 4
        
        return 0.5  # Default neutral score
    
    def get_aggregated_score(self, query: str) -> Dict[str, Any]:
        """
        Get aggregated fact-check score for a claim
        
        Returns:
            Dict with summary scores
        """
        results = self.search_claims(query, max_results=10)
        
        if not results:
            return {
                "has_factcheck": False,
                "average_rating": 0.5,
                "confidence": 0,
                "count": 0,
                "results": []
            }
        
        ratings = [r.confidence for r in results]
        avg_rating = sum(ratings) / len(ratings)
        
        # Calculate confidence based on number and recency of results
        confidence = min(95, len(results) * 15)
        
        return {
            "has_factcheck": True,
            "average_rating": avg_rating,
            "confidence": confidence,
            "count": len(results),
            "results": results[:3]  # Return top 3
        }

# Singleton instance
_factcheck_instance = None

def get_factcheck_client():
    global _factcheck_instance
    if _factcheck_instance is None:
        _factcheck_instance = GoogleFactCheckAPI()
    return _factcheck_instance