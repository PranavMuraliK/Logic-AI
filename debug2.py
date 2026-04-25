import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

try:
    with open("output.txt", "w") as f:
        f.write("Starting debug script...\n")
        from nlp_engine import NLPEngine
        from quantum_engine import QuantumEngine

        query = "Who won the FIFA World Cup in 2022?"
        
        # Mock docs
        doc_texts = [
            "The 2022 FIFA World Cup was an international football tournament held in Qatar. Argentina won the final against France.",
            "Qatar hosted the FIFA World Cup in 2022. It was a major tournament.",
            "Dogs are great pets and very loyal.",
            "France was the runner-up in the 2022 FIFA World Cup."
        ]
        candidates = ["Argentina", "Qatar", "Low confidence", "France"]
        
        nlp = NLPEngine()
        qnt = QuantumEngine()
        
        f.write("\n=== NLP Scores with doc_texts ===\n")
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np
            
            vectorizer = TfidfVectorizer()
            all_texts = [query] + doc_texts
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            
            query_vector = tfidf_matrix[0:1]
            answer_vectors = tfidf_matrix[1:]
            
            similarities = cosine_similarity(query_vector, answer_vectors)[0]
            f.write(f"Similarities: {similarities}\n")
        except Exception as e:
            f.write(f"TFIDF failed: {e}\n")
            
        f.write("\n=== NLP Scores with candidates ===\n")
        try:
            vectorizer = TfidfVectorizer()
            all_texts = [query] + candidates
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            
            query_vector = tfidf_matrix[0:1]
            answer_vectors = tfidf_matrix[1:]
            
            similarities = cosine_similarity(query_vector, answer_vectors)[0]
            f.write(f"Similarities: {similarities}\n")
        except Exception as e:
            f.write(f"TFIDF failed: {e}\n")
            
        f.write("\n=== Quantum Scores ===\n")
        q_vec = nlp.get_embeddings([query])[0]
        a_vecs_doc = nlp.get_embeddings(doc_texts)
        a_vecs_cand = nlp.get_embeddings(candidates)
        
        q_scores_doc = qnt.get_quantum_scores(q_vec, a_vecs_doc)
        q_scores_cand = qnt.get_quantum_scores(q_vec, a_vecs_cand)
        
        f.write(f"Quantum with docs: {q_scores_doc}\n")
        f.write(f"Quantum with candidates: {q_scores_cand}\n")
        f.write("Debug script finished.\n")
        
except Exception as e:
    import traceback
    with open("output.txt", "a") as f:
        f.write(f"Fatal error: {e}\n")
        f.write(traceback.format_exc())
