from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import urllib.parse

class CredibilityBiasEngine:
    def __init__(self):
        """
        Initialize the credibility and bias engine.
        Using VADER for fast sentiment analysis, mapping high emotional valence 
        to 'Bias' in objective answering contexts.
        """
        self.analyzer = SentimentIntensityAnalyzer()
        
    def assess_credibility(self, url, content_length):
        """
        Heuristic-based credibility scoring (0-100%).
        - Domain Authority (.edu, .gov are high)
        - HTTPS usage
        - Content length (too short might be low quality)
        """
        score = 50.0 # Base score
        
        try:
            parsed_url = urllib.parse.urlparse(url)
            domain = parsed_url.netloc.lower()
            
            if parsed_url.scheme == 'https':
                score += 10
                
            if domain.endswith('.edu') or domain.endswith('.gov'):
                score += 30
            elif domain.endswith('.org'):
                score += 15
            elif domain.endswith('.com') or domain.endswith('.net'):
                score += 5
            
            # Subdomains like wikipedia are generally more credible than random blogs
            if 'wikipedia.org' in domain or 'scholar.google' in domain:
                score += 20
                
            # Reward substantial content
            if content_length > 500:
                score += 10
            elif content_length < 50:
                score -= 20
                
        except:
            pass
            
        return min(max(score, 0.0), 100.0)
        
    def detect_bias(self, text):
        """
        Analyzes the text for subjective/emotional bias.
        In an objective QA system, high positive or negative sentiment 
        often correlates with opinionated (biased) content.
        Returns: Tuple of (Category, Raw_Score)
        """
        vs = self.analyzer.polarity_scores(text)
        
        # Compound score is between -1 (most extreme negative) and +1 (most extreme positive)
        compound = abs(vs['compound'])
        
        if compound > 0.75:
            category = "Highly Biased"
        elif compound > 0.3:
            category = "Slightly Biased"
        else:
            category = "Neutral"
            
        return category, compound

if __name__ == '__main__':
    engine = CredibilityBiasEngine()
    url = "https://en.wikipedia.org/wiki/Quantum_computing"
    text = "Quantum computing is obviously the absolute best and most incredible technology ever! Traditional computers are garbage."
    
    credibility = engine.assess_credibility(url, len(text))
    bias_cat, bias_val = engine.detect_bias(text)
    
    print(f"Credibility Score: {credibility}%")
    print(f"Bias Detection: {bias_cat} (Score: {bias_val})")
