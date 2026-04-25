import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM,
                          AutoModelForQuestionAnswering)
import torch
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize
import re
import os


# ─── NLTK bootstrap ────────────────────────────────────────────────────────────
for _pkg in ('stopwords', 'punkt', 'punkt_tab'):
    try:
        nltk.data.find(
            f'tokenizers/{_pkg}' if 'punkt' in _pkg else f'corpora/{_pkg}'
        )
    except LookupError:
        nltk.download(_pkg, quiet=True)


class NLPEngine:
    """
    NLP Engine combining:
      • SentenceTransformer  – semantic similarity scoring
      • RoBERTa (SQuAD2)    – extractive QA for precise answer spans
      • Flan-T5              – generative fallback when RoBERTa confidence is low
    """

    # ─── Generic / low-quality answer tokens to reject ─────────────────────
    _GENERIC = frozenset({
        'he', 'she', 'it', 'they', 'we', 'i', 'you', 'this', 'that',
        'these', 'those', 'his', 'her', 'its', 'their', 'our', 'my',
        'the', 'a', 'an', 'yes', 'no',
    })

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        # Semantic embedding model
        self.model = SentenceTransformer(model_name)

        # NLTK utilities
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

        # ── Extractive QA (RoBERTa fine-tuned on SQuAD2) ────────────────────
        _qa_model_name = "deepset/roberta-base-squad2"
        print(f"[NLPEngine] Loading extractive QA model ({_qa_model_name})…")
        self.qa_tokenizer = AutoTokenizer.from_pretrained(_qa_model_name)
        self.qa_model = AutoModelForQuestionAnswering.from_pretrained(_qa_model_name)
        self.qa_model.eval()

        # ── Generative fallback (Flan-T5 Large) ─────────────────────────────
        print("[NLPEngine] Loading generative fallback model (flan-t5-large)…")
        self.tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
        self.llm = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large")

        self.gemini_client = None   # set externally by app.py if needed

    # ═══════════════════════════════════════════════════════════════════════════
    # EMBEDDING & SIMILARITY
    # ═══════════════════════════════════════════════════════════════════════════

    def get_embeddings(self, texts):
        """Return SentenceTransformer embeddings as numpy array."""
        return self.model.encode(texts, convert_to_numpy=True)

    def calculate_semantic_similarities(self, query: str, answers: list[str]):
        """
        Cosine similarity between query embedding and answer embeddings.
        Results are min-max scaled to the full [0, 1] range.
        """
        if not answers:
            return []
        try:
            q_emb = self.get_embeddings([query])
            a_emb = self.get_embeddings(answers)
            raw = cosine_similarity(q_emb, a_emb)[0]
            raw = np.clip(raw, 0.0, 1.0)
            lo, hi = raw.min(), raw.max()
            scaled = (raw - lo) / (hi - lo + 1e-8)
            return [round(float(s), 4) for s in scaled]
        except Exception:
            return [0.0] * len(answers)

    # ═══════════════════════════════════════════════════════════════════════════
    # ANSWER QUALITY HELPERS
    # ═══════════════════════════════════════════════════════════════════════════

    def _is_generic(self, text: str) -> bool:
        """Return True if the answer is too vague to be useful."""
        tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
        if len(tokens) < 2:
            return True
        if all(t in self._GENERIC for t in tokens):
            return True
        return False

    def _validate_question_type(self, question: str, answer: str) -> bool:
        """
        Light rule-based check: does the answer match the expected entity type?
        Returns True if the answer passes (or if we can't determine the type).
        """
        q_lower = question.lower().strip()
        a_lower = answer.lower()

        if q_lower.startswith('who'):
            # Expect a name (capital letters as signal)
            has_caps = bool(re.search(r'[A-Z][a-z]+', answer))
            return has_caps

        if q_lower.startswith('where') or q_lower.startswith('which country') \
                or q_lower.startswith('which city'):
            # Expect a place — look for capital word
            return bool(re.search(r'[A-Z][a-z]+', answer))

        if q_lower.startswith('when') or q_lower.startswith('what year') \
                or q_lower.startswith('what date'):
            # Expect a date / year
            return bool(re.search(r'\b(19|20)\d{2}\b|\b\d{1,2}\s+\w+\s+\d{4}\b', answer))

        return True  # unknown type — allow

    def _grammatical_answer(self, question: str, span: str) -> str:
        """
        Convert a raw extracted span into a clean, complete sentence explanation.
        Example:  question="Who is PM of India?"  span="Narendra Modi"
                  → "Narendra Modi is the Prime Minister of India."
        """
        q = question.strip().rstrip('?').strip()
        span = span.strip()

        q_lower = q.lower()
        if q_lower.startswith('who is') or q_lower.startswith('who was'):
            # "Who is the X of Y?" → "<span> is the X of Y."
            remainder = re.sub(r'^who (is|was)\s+', '', q_lower, flags=re.IGNORECASE).strip()
            return f"{span} is {remainder}.".capitalize()

        if q_lower.startswith('who'):
            return f"{span} is the answer to: {q}."

        if q_lower.startswith(('where is', 'where was', 'where are')):
            remainder = re.sub(r'^where (is|was|are)\s+', '', q_lower, flags=re.IGNORECASE).strip()
            return f"{span} is where {remainder} is located.".capitalize()

        if q_lower.startswith('when'):
            remainder = re.sub(r'^when (did|was|is|were)\s+', '', q_lower,
                               flags=re.IGNORECASE).strip()
            return f"{span} is when {remainder}.".capitalize()

        if q_lower.startswith('what is') or q_lower.startswith('what was'):
            remainder = re.sub(r'^what (is|was)\s+', '', q_lower, flags=re.IGNORECASE).strip()
            return f"{remainder.capitalize()} is {span}."

        # Fallback: embed span in a generic sentence
        return f"The answer is: {span}."

    # ═══════════════════════════════════════════════════════════════════════════
    # EXTRACTIVE QA  (MAIN METHOD)
    # ═══════════════════════════════════════════════════════════════════════════

    def _roberta_extract(self, question: str, context: str):
        """
        Run RoBERTa QA directly (no pipeline) and return (answer_span, confidence).
        Splits long contexts into chunks to stay within token limits.
        """
        max_words = 350
        step = 280
        words = context.split()
        chunks = []
        for start in range(0, max(1, len(words)), step):
            chunk = ' '.join(words[start: start + max_words])
            if chunk.strip():
                chunks.append(chunk)

        best_answer, best_score = '', 0.0
        for chunk in chunks:
            try:
                inputs = self.qa_tokenizer(
                    question, chunk,
                    return_tensors='pt',
                    truncation=True,
                    max_length=512,
                    stride=128,
                    return_overflowing_tokens=False,
                )
                with torch.no_grad():
                    outputs = self.qa_model(**inputs)

                start_logits = outputs.start_logits[0]
                end_logits   = outputs.end_logits[0]

                # Best start/end pair (end >= start, within 50 tokens)
                start_idx = int(torch.argmax(start_logits))
                # Only search end positions after start
                end_logits_masked = end_logits.clone()
                end_logits_masked[:start_idx] = -1e9
                end_idx = int(torch.argmax(end_logits_masked))

                # Skip impossible / CLS token answers
                if end_idx < start_idx or (end_idx - start_idx) > 50:
                    continue

                # Confidence approximation: softmax prob product
                import torch.nn.functional as F
                s_prob = float(F.softmax(start_logits, dim=0)[start_idx])
                e_prob = float(F.softmax(end_logits,   dim=0)[end_idx])
                score  = (s_prob + e_prob) / 2.0

                # Decode the answer span
                token_ids = inputs['input_ids'][0][start_idx: end_idx + 1]
                answer = self.qa_tokenizer.decode(token_ids, skip_special_tokens=True).strip()

                if answer and score > best_score:
                    best_answer = answer
                    best_score  = score
            except Exception:
                continue

        return best_answer.strip(), float(best_score)

    def _flan_generate(self, question: str, context: str) -> str:
        """Generative fallback: use Flan-T5 when RoBERTa confidence is too low."""
        prompt = (
            "Answer the following question in ONE clear, complete sentence "
            "using ONLY the provided context. "
            "If the context does not contain the answer, say "
            "\"I cannot determine the answer from this context.\"\n\n"
            f"Context:\n{context[:2000]}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt",
                                    truncation=True, max_length=1024)
            outputs = self.llm.generate(**inputs, max_new_tokens=120,
                                        num_beams=4, early_stopping=True)
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        except Exception as e:
            return ""

    def extract_exact_answer(self, question: str, context: str):
        """
        Full answer extraction pipeline:
          1. RoBERTa extractive QA  → precise span + confidence
          2. Filter generic / type-invalid answers
          3. Convert span → grammatical sentence
          4. Flan-T5 generative fallback if confidence < 0.45
          5. Return (clean_answer, confidence)
        """
        QA_THRESHOLD = 0.45

        # ── Step 1: Extractive ─────────────────────────────────────────────
        span, qa_conf = self._roberta_extract(question, context)

        # ── Step 2: Filter & validate ──────────────────────────────────────
        use_extractive = (
            qa_conf >= QA_THRESHOLD
            and len(span.split()) >= 2
            and not self._is_generic(span)
            and self._validate_question_type(question, span)
        )

        if use_extractive:
            # ── Step 3: Make it a clean sentence ──────────────────────────
            clean_answer = self._grammatical_answer(question, span)
            final_confidence = min(0.99, qa_conf)
            return clean_answer, final_confidence

        # ── Step 4: Generative fallback ────────────────────────────────────
        generated = self._flan_generate(question, context)

        if generated and "cannot determine" not in generated.lower():
            return generated, max(0.1, qa_conf)

        # ── Step 5: Extract best sentence from context as last resort ──────
        try:
            sentences = sent_tokenize(context)
            q_emb = self.get_embeddings([question])
            s_emb = self.get_embeddings(sentences)
            sims = cosine_similarity(q_emb, s_emb)[0]
            best = sentences[int(np.argmax(sims))].strip()
            return best, 0.1
        except Exception:
            return "Low confidence answer – verification recommended", 0.05


if __name__ == "__main__":
    engine = NLPEngine()
    tests = [
        ("Who is the Prime Minister of India?",
         "Narendra Modi is the Prime Minister of India since 2014. He leads the Bharatiya Janata Party (BJP)."),
        ("Who won the FIFA World Cup in 2022?",
         "The 2022 FIFA World Cup was held in Qatar. Argentina won the final, defeating France on penalties."),
        ("What is the capital of France?",
         "France is a country in Western Europe. Its capital city is Paris, which is also the largest city."),
    ]
    for q, ctx in tests:
        answer, conf = engine.extract_exact_answer(q, ctx)
        print(f"Q: {q}")
        print(f"A: {answer}  (conf={conf:.2f})")
        print()
