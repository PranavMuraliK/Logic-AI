import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from nlp_engine import NLPEngine
from quantum_engine import QuantumEngine

nlp = NLPEngine()
qnt = QuantumEngine()

query = "Who won the FIFA World Cup in 2022?"
answers = [
    "Argentina won the FIFA World Cup 2022.",
    "Low confidence answer – verification recommended",
    "Qatar (Low confidence answer – verification recommended)"
]

print("=== NLP TF-IDF Scores ===")
nlp_scores = nlp.calculate_tfidf_similarities(query, answers)
print(nlp_scores)

print("\n=== Quantum Scores ===")
q_vec = nlp.get_embeddings([query])[0]
a_vecs = nlp.get_embeddings(answers)
q_scores = qnt.get_quantum_scores(q_vec, a_vecs)
print(q_scores)
