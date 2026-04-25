import numpy as np
from sklearn.preprocessing import normalize


class QuantumEngine:
    """
    Quantum-Inspired Similarity Engine.

    Uses amplitude encoding: classical embedding vectors are L2-normalized
    to unit vectors (quantum states |ψ⟩), and fidelity is computed as:

        Fidelity(|ψ⟩, |φ⟩) = |⟨ψ|φ⟩|²

    This is equivalent to the expected outcome of the quantum SWAP-test.
    Scores are then min-max scaled so the full 0→1 range is used.
    """

    def get_quantum_scores(self, query_embedding, doc_embeddings):
        """
        Compute quantum-inspired similarity between a query and a list of documents.

        Args:
            query_embedding: 1-D numpy array (single embedding)
            doc_embeddings:  2-D numpy array (N embeddings)

        Returns:
            List of float scores in [0, 1], min-max scaled.
        """
        # Reshape query to (1, dim) for sklearn normalize
        q = np.array(query_embedding, dtype=np.float64).reshape(1, -1)
        d = np.array(doc_embeddings, dtype=np.float64)

        if d.ndim == 1:
            d = d.reshape(1, -1)

        # L2 normalize → unit vectors (quantum state encoding)
        q_norm = normalize(q, norm='l2')            # (1, dim)
        d_norm = normalize(d, norm='l2')            # (N, dim)

        # Inner products: q_norm @ d_norm.T  →  shape (1, N)
        inner_products = np.dot(q_norm, d_norm.T)[0]   # (N,)

        # Quantum fidelity = |⟨ψ|φ⟩|²
        fidelity_scores = np.clip(inner_products ** 2, 0.0, 1.0)

        # Replace any NaN
        fidelity_scores = np.nan_to_num(fidelity_scores, nan=0.0)

        # Min-max scale so scores spread across 0→1
        s_min, s_max = fidelity_scores.min(), fidelity_scores.max()
        if s_max - s_min > 1e-8:
            scaled = (fidelity_scores - s_min) / (s_max - s_min)
        else:
            scaled = fidelity_scores  # all equal — keep as computed

        return [round(float(s), 4) for s in scaled]


if __name__ == '__main__':
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__)))
    from nlp_engine import NLPEngine

    nlp = NLPEngine()
    query = "Who won the FIFA World Cup in 2022?"
    answers = [
        "Argentina won the FIFA World Cup in 2022.",
        "France was the runner-up of the 2022 World Cup.",
        "Dogs are great pets.",
    ]
    q_vec = nlp.get_embeddings([query])[0]
    a_vecs = nlp.get_embeddings(answers)

    qe = QuantumEngine()
    scores = qe.get_quantum_scores(q_vec, a_vecs)
    print("Quantum Fidelity Scores (scaled):")
    for ans, s in zip(answers, scores):
        print(f"  {s:.4f}  |  {ans}")
