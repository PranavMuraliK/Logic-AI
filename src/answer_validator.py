"""
answer_validator.py
───────────────────
Question-type aware answer validation and scoring using NLTK NER.

Provides:
  • detect_question_type(query)  → str label
  • validate_and_score(query, answer) → (is_valid: bool, boost: float, penalty: float)
"""

import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk

# ── Question-type → accepted NER labels ────────────────────────────────────────
_Q_TYPE_MAP = {
    "PERSON":   {"PERSON"},
    "LOCATION": {"GPE", "LOCATION", "FACILITY"},
    "DATE":     {"DATE", "TIME"}, # NLTK doesn't extract DATE by default but we map CD
    "ENTITY":   {"PERSON", "ORGANIZATION", "GPE", "FACILITY"},
    "OBJECT":   {"ORGANIZATION", "PRODUCT"},
    "GENERAL":  set(),
}

# Descriptive/filler words that signal a bad match
_DESCRIPTIVE_WORDS = frozenset({
    "will", "held", "event", "tournament", "competition",
    "scheduled", "teams", "countries", "participants", "begins",
    "approximately", "discuss", "ceremony",
})


def detect_question_type(query: str) -> str:
    """
    Return a question-type label: PERSON / LOCATION / DATE / ENTITY / OBJECT / GENERAL.
    Uses keyword pattern matching on the question stem.
    """
    q = query.lower().strip()

    if re.search(r'\bwho\b', q):
        return "PERSON"

    if re.search(r'\bwhere\b|\bwhich (country|city|place|location|state|region)\b', q):
        return "LOCATION"

    if re.search(r'\bwhen\b|\bwhat (year|date|time|day)\b', q):
        return "DATE"

    if re.search(r'\bwon\b|\bwinner\b|\bchampion\b|\bbeat\b|\bdefeated\b'
                  r'|\bwhich (team|country|club|nation|side)\b', q):
        return "ENTITY"

    if re.search(r'\bwhat (is|are|was|were)\b', q):
        return "OBJECT"

    return "GENERAL"


def extract_entities_nltk(text: str) -> set:
    """Extract standard entity labels and custom date patterns using NLTK."""
    tokens = word_tokenize(text)
    tags = pos_tag(tokens)
    chunked = ne_chunk(tags)

    entities = set()
    for chunk in chunked:
        if hasattr(chunk, 'label'):
            entities.add(chunk.label())
    
    # Custom rule for DATE (since ne_chunk doesn't natively tag dates well)
    # If we see CD (cardinal digits) matching a year/date format
    has_date = bool(re.search(r'\b(19|20)\d{2}\b|\b\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[A-Za-z]*\s+\d{4}\b', text))
    if has_date:
        entities.add("DATE")
        
    return entities


def validate_and_score(query: str, answer: str) -> tuple[bool, float, float]:
    """
    Validate an answer against the expected question type using NER.

    Returns
    -------
    is_valid : bool    – False if answer is clearly wrong type and VERY confident
    boost    : float   – Extra score to add  (0.0 – 0.25)
    penalty  : float   – Score to subtract   (0.0 – 0.25)
    """
    q_type = detect_question_type(query)
    entities = extract_entities_nltk(answer)
    
    word_count    = len(answer.split())
    answer_lower  = answer.lower()

    # 1. Determine boost: does the answer contain the expected entity type?
    boost = 0.0
    expected_labels = _Q_TYPE_MAP.get(q_type, set())
    if expected_labels:
        if any(lbl in expected_labels for lbl in entities):
            boost = 0.20          # strong entity match
        elif entities:
            boost = 0.08          # some entity, not the ideal one
    else:
        boost = 0.05              # GENERAL — small default boost

    # 2. Determine penalty
    penalty = 0.0

    # Too long — likely a descriptive sentence rather than a fact
    if word_count > 25:
        penalty += 0.15
    elif word_count > 15:
        penalty += 0.07

    # Contains descriptive filler words
    words = set(answer_lower.split())
    desc_count = len(words & _DESCRIPTIVE_WORDS)
    if desc_count >= 2:
        penalty += 0.10
    elif desc_count == 1:
        penalty += 0.04

    # No entities at all for a type-specific question
    if expected_labels and not entities:
        penalty += 0.12

    # 3. Hard invalidity: very short & only stop-words (caught earlier, extra safety)
    is_valid = not (word_count < 2)

    return is_valid, round(boost, 4), round(penalty, 4)


if __name__ == "__main__":
    tests = [
        ("Who won FIFA World Cup 2022?",
         "Argentina won the FIFA World Cup in 2022."),
        ("Who won FIFA World Cup 2022?",
         "The FIFA World Cup 2022 was held in Qatar with 32 teams participating."),
        ("Where is the Eiffel Tower?",
         "Paris is where the Eiffel Tower is located."),
        ("When did World War II end?",
         "World War II ended in 1945."),
    ]
    for q, a in tests:
        q_type = detect_question_type(q)
        valid, boost, penalty = validate_and_score(q, a)
        print(f"Q-Type: {q_type:10s} | valid={valid} boost={boost:.2f} "
              f"penalty={penalty:.2f} | A: {a}")
