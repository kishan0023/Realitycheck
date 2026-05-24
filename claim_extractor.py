"""
Simple claim extraction using spaCy dependency parsing.
Requires: pip install spacy && python -m spacy download en_core_web_sm
"""

import spacy

try:
    nlp = spacy.load("en_core_web_sm")
except:
    # fallback if model not available
    nlp = None

def extract_claims(text: str, min_length: int = 20) -> list:
    """Extract sentences that are likely to contain factual assertions."""
    if nlp is None:
        # fallback: split on period and return long sentences
        sents = [s.strip() for s in text.split('.') if len(s.strip()) > min_length]
        return sents

    doc = nlp(text)
    claims = []
    for sent in doc.sents:
        sent_text = sent.text.strip()
        if len(sent_text) < min_length:
            continue
        # Simple heuristic: sentence contains a verb and a subject
        has_subj = any(tok.dep_ in ("nsubj", "nsubjpass") for tok in sent)
        has_verb = any(tok.pos_ == "VERB" for tok in sent)
        if has_subj and has_verb:
            claims.append(sent_text)
        else:
            # if it's a longer noun phrase, still include
            if len(sent_text.split()) > 7:
                claims.append(sent_text)
    return claims

# Test
if __name__ == "__main__":
    t = "The government has passed a new law. Many people are unhappy. Experts say it may affect the economy."
    print(extract_claims(t))