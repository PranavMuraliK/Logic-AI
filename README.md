# LogicAI: Cinematic Quantum-NLP Intelligence System 🌌

**LogicAI** is an ultra-premium, multi-modal Question Answering system that fuses Classical NLP with Quantum-Inspired computing techniques. Wrapped in a stunning "Pressurised Deep Navy & Molten Gold" cinematic interface, it acquires external contextual data, processes it through advanced embeddings, and deduces the most accurate, credible, and unbiased answers.

---

## 🚀 Overview

LogicAI goes beyond standard search engines by evaluating not just the semantic similarity of text, but also the **credibility** and **bias** of the sources. It takes traditional NLP a step further by translating classical text embeddings into quantum statevectors to measure state fidelity, acting as a highly advanced similarity comparator.

## ✨ Key Features

*   **Cinematic Web Interface:** A premium aesthetic featuring 3D spatial depth, staggered load animations, custom cursor interactions, and a responsive bento-grid layout.
*   **Live Data Acquisition:** Scrapes real-time web search results based on user queries and sanitizes the data.
*   **Classical NLP Engine:** Utilizes BERT/Transformer embeddings and TF-IDF for cosine similarity semantic matching.
*   **Quantum-Inspired Processing:** Uses `Qiskit` to translate classical embeddings into quantum statevectors, measuring state fidelity to simulate a SWAP test on quantum hardware.
*   **Credibility & Bias Engine:** Evaluates domain authority (e.g., `.edu` vs `.xyz`) and runs sentiment classification to flag heavily biased or subjective sources.
*   **Explainable Trust Ranking:** Fuses NLP scores, Quantum scores, Credibility metrics, and Bias penalties into a single, logical Final Trust Score.

---

## 🧠 System Architecture & Workflow

The LogicAI system intercepts a user query, acquires external contextual data, and processes it through a multi-stage classical and quantum computing pipeline.

### System Workflow
```mermaid
graph TD
    A[User Inputs Query] --> B[NLP Preprocessing]
    B --> C[Data Acquisition Web Crawler / API]
    C --> D[Data Preprocessing & Cleaning]
    
    D --> E[Feature Extraction Embeddings/Keywords]
    
    E --> F[NLP Similarity BERT/Cosine]
    E --> G[Quantum-Inspired Processing State Fidelity]
    
    D --> H[Credibility Analysis]
    D --> I[Bias Detection Sentiment/Topic]
    
    F --> J[Ranking & Explainability Aggregator]
    G --> J
    H --> J
    I --> J
    
    J --> K[Final Output UI]
    K --> L[Top Answer, Comparisons, Domain, Trust Level]
```

### Data Flow Diagram (Level 2 - Scoring)
```mermaid
graph TD
    Input[Clean Text Passages] --> E1(Generate TF-IDF Vectors)
    Input --> E2(Generate BERT Embeddings)
    
    E1 --> N1(Classic Cosine Similarity vs Query)
    E2 --> N1
    
    E2 --> Q1(Normalize & Quantize to Statevectors)
    Q1 --> Q2(Simulate Quantum Overlap/Fidelity vs Query)
    
    N1 --> Output1[NLP Score]
    Q2 --> Output2[Quantum Score]
```

---

## ⚙️ Algorithms Under the Hood

### Classical NLP Algorithms
* **Tokenization & Processing**: Identifying word roots and cleaning noise.
* **TF-IDF**: Evaluating how important a word is to a document in a corpus.
* **Cosine Similarity**: Vector space model taking the dot product of two vectors divided by their magnitudes.

### Quantum-Inspired Algorithms
* **Amplitude Encoding**: Encoding classical data points into the amplitudes of a quantum state. For a normalized vector $x$, the quantum state $|x\rangle = \sum x_i |i\rangle$.
* **State Fidelity / Overlap**: Measures the closeness of two quantum states ($|\langle\psi|\phi\rangle|^2$). We construct statevectors of the query and documents and compute their fidelity to act as a quantum similarity score. 

---

## 🧪 Evaluation Metrics

1. **Accuracy/Relevance (MRR - Mean Reciprocal Rank)**: Position of the correct answer in the ranked list.
2. **Speed Execution Difference**: Comparing execution time of Classical vs. Quantum simulation.
3. **Credibility Verification**: Checking if reputed sources consistently rank higher than fake sources when weighted.
4. **Bias Filtering Rate**: Percentage of highly biased subjective text pushed accurately to the bottom of the ranks.
