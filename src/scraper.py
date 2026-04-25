import re
from duckduckgo_search import DDGS
import textwrap

def clean_text(text):
    """Clean up whitespace and short lines from raw text."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def chunk_text(text, max_words=100):
    """
    Split long text into smaller logical chunks so the similarity scorer 
    can evaluate specific paragraphs rather than whole noisy articles.
    """
    words = text.split()
    chunks = [' '.join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    return chunks

def web_search_and_extract(query, num_results=5):
    """
    Uses DuckDuckGo Search API to find relevant web snippets and links.
    We fetch slightly more results and chunk them to find the true best answers.
    """
    results = []
    
    try:
        # DDGS provides an unofficial API to duckduckgo
        with DDGS() as ddgs:
            # We use text search
            search_results = list(ddgs.text(query, max_results=num_results))
            
            for item in search_results:
                title = item.get('title', 'Unknown Title')
                url = item.get('href', 'Unknown URL')
                snippet = item.get('body', '')
                
                # Clean the snippet
                snippet = clean_text(snippet)
                
                if len(snippet) < 20: 
                    continue # Ignore very short/useless snippets
                
                # For better granularity, we chunk the text if it's long,
                # though DDG snippets are usually ~1-2 sentences. 
                # If we had a full web scraper, we'd chunk full page HTML here.
                chunks = chunk_text(snippet, max_words=60)
                
                for chunk in chunks:
                    results.append({
                        "title": title,
                        "url": url,
                        "content": chunk
                    })
                    
    except Exception as e:
        print(f"Error fetching data via DDG: {e}")
        # Return fallback dummy data for demonstration
        results = [
            {
                "title": "Quantum Computing Basics",
                "url": "https://example.com/quantum",
                "content": "Quantum computing uses phenomena in quantum mechanics such as superposition and entanglement. It promises to solve complex problems much faster than classical computers."
            }
        ]
        
    # Deduplicate exact content to avoid spam in ranking
    unique_content = set()
    deduped_results = []
    for r in results:
        if r['content'] not in unique_content:
            unique_content.add(r['content'])
            deduped_results.append(r)
            
    return deduped_results

if __name__ == "__main__":
    docs = web_search_and_extract("What is Quantum Computing?")
    print(f"Fetched {len(docs)} documents.")
    for d in docs:
        print(f"[{d['title']}]\n{textwrap.fill(d['content'], 80)}\n")
