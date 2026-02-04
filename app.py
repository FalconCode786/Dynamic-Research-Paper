# app.py - Core Flask Application
import os
import json
import pickle
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from flask import Flask, render_template, request, jsonify, session
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import DBSCAN
import requests
import re
from typing import List, Dict, Tuple

app = Flask(__name__)
app.secret_key = os.urandom(24)

# ============ CONFIGURATION ============
# Free Hugging Face Inference API (no API key required for public models, 
# or use local lightweight models)
HF_API_URL = "https://api-inference.huggingface.co/models/sentence-transformers/all-MiniLM-L6-v2"
HF_API_KEY = os.getenv("HF_API_KEY", None)  # Optional, works without for rate limits

# Local lightweight alternative: scikit-learn based
USE_LOCAL_EMBEDDINGS = True  # Set to False if you have HF_API_KEY

# ============ DATA STORAGE (In-Memory with Persistence) ============
DATA_FILE = "user_data.pkl"
PAPERS_FILE = "papers_db.json"

class ResearchRecommender:
    def __init__(self):
        self.users = {}  # user_id -> UserProfile
        self.papers_db = self._load_papers()
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.paper_vectors = None
        self._compute_paper_vectors()
    
    def _load_papers(self) -> List[Dict]:
        """Load or generate research paper database"""
        if os.path.exists(PAPERS_FILE):
            with open(PAPERS_FILE, 'r') as f:
                return json.load(f)
        
        # Seed with diverse research areas for demonstration
        papers = [
            # Machine Learning
            {"id": "ml_001", "title": "Attention Is All You Need", "abstract": "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms.", "authors": ["Vaswani et al."], "category": "ml", "year": 2017, "url": "https://arxiv.org/abs/1706.03762"},
            {"id": "ml_002", "title": "Deep Residual Learning for Image Recognition", "abstract": "We present a residual learning framework to ease the training of networks that are substantially deeper.", "authors": ["He et al."], "category": "ml", "year": 2016, "url": "https://arxiv.org/abs/1512.03385"},
            {"id": "ml_003", "title": "BERT: Pre-training of Deep Bidirectional Transformers", "abstract": "We introduce a new language representation model called BERT.", "authors": ["Devlin et al."], "category": "ml", "year": 2019, "url": "https://arxiv.org/abs/1810.04805"},
            {"id": "ml_004", "title": "Generative Adversarial Networks", "abstract": "We propose a new framework for estimating generative models via adversarial process.", "authors": ["Goodfellow et al."], "category": "ml", "year": 2014, "url": "https://arxiv.org/abs/1406.2661"},
            {"id": "ml_005", "title": "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", "abstract": "The key idea is to randomly drop units from the neural network during training.", "authors": ["Srivastava et al."], "category": "ml", "year": 2014, "url": "https://jmlr.org/papers/v15/srivastava14a.html"},
            
            # Quantum Computing
            {"id": "qc_001", "title": "Quantum supremacy using a programmable superconducting processor", "abstract": "Quantum processors based on superconducting qubits can now perform computations in a Hilbert space of dimension 2^53.", "authors": ["Arute et al."], "category": "quantum", "year": 2019, "url": "https://www.nature.com/articles/s41586-019-1666-5"},
            {"id": "qc_002", "title": "Quantum Algorithm for Linear Systems of Equations", "abstract": "We present a quantum algorithm to solve systems of linear equations.", "authors": ["Harrow et al."], "category": "quantum", "year": 2009, "url": "https://arxiv.org/abs/0811.3171"},
            {"id": "qc_003", "title": "Fault-tolerant quantum computation with high threshold", "abstract": "We present a quantum error-correcting code that protects against general errors.", "authors": ["Kitaev"], "category": "quantum", "year": 1997, "url": "https://arxiv.org/abs/quant-ph/9707021"},
            {"id": "qc_004", "title": "Quantum machine learning", "abstract": "We analyze the prospects of quantum machine learning algorithms.", "authors": ["Biamonte et al."], "category": "quantum", "year": 2017, "url": "https://www.nature.com/articles/nature23474"},
            
            # Biology/Genomics
            {"id": "bio_001", "title": "CRISPR-Cas9 Structures and Mechanisms", "abstract": "CRISPR-Cas9 is an RNA-guided endonuclease that generates double-strand breaks in DNA.", "authors": ["Doudna & Charpentier"], "category": "biology", "year": 2014, "url": "https://www.science.org/doi/10.1126/science.1258096"},
            {"id": "bio_002", "title": "The Human Genome Project", "abstract": "The Human Genome Project has generated a reference sequence of the human genome.", "authors": ["International Human Genome Consortium"], "category": "biology", "year": 2001, "url": "https://www.nature.com/articles/35057062"},
            {"id": "bio_003", "title": "AlphaFold: Protein Structure Prediction", "abstract": "We present AlphaFold, a system that predicts protein structures with high accuracy.", "authors": ["Jumper et al."], "category": "biology", "year": 2021, "url": "https://www.nature.com/articles/s41586-021-03819-2"},
            
            # Climate Science
            {"id": "climate_001", "title": "Climate Change 2021: The Physical Science Basis", "abstract": "Comprehensive assessment of the physical science basis of climate change.", "authors": ["IPCC"], "category": "climate", "year": 2021, "url": "https://www.ipcc.ch/report/ar6/wg1/"},
            {"id": "climate_002", "title": "Carbon Dioxide and Climate: A Scientific Assessment", "abstract": "We assess the impact of CO2 on global climate patterns.", "authors": ["Charney et al."], "category": "climate", "year": 1979, "url": "https://www.nap.edu/catalog/12181/carbon-dioxide-and-climate-a-scientific-assessment"},
            
            # Neuroscience
            {"id": "neuro_001", "title": "The Blue Brain Project", "abstract": "We are building a digital reconstruction of the brain using supercomputing.", "authors": ["Markram"], "category": "neuroscience", "year": 2006, "url": "https://www.nature.com/articles/npjsba201610"},
            {"id": "neuro_002", "title": "Grid cells in entorhinal cortex", "abstract": "We report the discovery of grid cells that provide spatial representation.", "authors": ["Hafting et al."], "category": "neuroscience", "year": 2005, "url": "https://www.nature.com/articles/nature03749"},
            
            # Robotics
            {"id": "robot_001", "title": "Probabilistic Robotics", "abstract": "We introduce algorithms for perception and navigation in uncertain environments.", "authors": ["Thrun et al."], "category": "robotics", "year": 2005, "url": "https://mitpress.mit.edu/9780262201629/probabilistic-robotics/"},
            {"id": "robot_002", "title": "Deep Reinforcement Learning for Robotic Manipulation", "abstract": "We apply deep RL to learn complex manipulation tasks.", "authors": ["Levine et al."], "category": "robotics", "year": 2016, "url": "https://arxiv.org/abs/1509.06113"},
        ]
        
        with open(PAPERS_FILE, 'w') as f:
            json.dump(papers, f)
        return papers
    
    def _compute_paper_vectors(self):
        """Pre-compute TF-IDF vectors for all papers (lightweight local method)"""
        texts = [f"{p['title']} {p['abstract']}" for p in self.papers_db]
        self.paper_vectors = self.vectorizer.fit_transform(texts)
    
    def get_user(self, user_id: str):
        if user_id not in self.users:
            self.users[user_id] = UserProfile(user_id, self)
        return self.users[user_id]
    
    def get_paper_by_id(self, paper_id: str) -> Dict:
        return next((p for p in self.papers_db if p['id'] == paper_id), None)
    
    def save(self):
        with open(DATA_FILE, 'wb') as f:
            pickle.dump({uid: user.to_dict() for uid, user in self.users.items()}, f)
    
    def load(self):
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, 'rb') as f:
                data = pickle.load(f)
                for uid, udata in data.items():
                    self.users[uid] = UserProfile.from_dict(uid, udata, self)


class UserProfile:
    def __init__(self, user_id: str, recommender: ResearchRecommender):
        self.user_id = user_id
        self.recommender = recommender
        
        # Reading behavior tracking
        self.reading_history = []  # List of (paper_id, timestamp, dwell_time, interaction_score)
        self.interest_vector = None  # Current interest embedding
        self.interest_history = []  # Historical interest vectors for pivot detection
        
        # Pivot detection
        self.current_cluster = None  # Current research cluster
        self.cluster_history = []  # (cluster_id, start_time, end_time)
        self.pivot_confidence = 0.0  # 0-1 scale
        
        # Dynamic weights (learned from behavior)
        self.category_weights = defaultdict(float)
        self.author_weights = defaultdict(float)
        self.keyword_weights = defaultdict(float)
        
        # Session state
        self.last_recommendations = []
        self.reading_session_start = None
    
    def record_interaction(self, paper_id: str, action: str, metadata: dict = None):
        """
        Records user interaction with a paper.
        Actions: 'view', 'dwell', 'scroll', 'save', 'cite', 'dismiss'
        """
        timestamp = datetime.now()
        paper = self.recommender.get_paper_by_id(paper_id)
        if not paper:
            return
        
        # Calculate interaction score based on action type
        base_scores = {
            'view': 1,
            'dwell': 2,      # Time spent reading
            'scroll': 0.5,   # Deep reading indicator
            'save': 5,       # Strong interest
            'cite': 10,      # Very strong interest (would cite)
            'dismiss': -3,   # Negative signal
            'quick_close': -2  # Bounced immediately
        }
        
        score = base_scores.get(action, 1)
        
        # Time decay: recent interactions weighted more
        time_factor = 1.0
        
        # Update reading history
        self.reading_history.append({
            'paper_id': paper_id,
            'timestamp': timestamp,
            'action': action,
            'score': score,
            'category': paper['category'],
            'keywords': self._extract_keywords(paper)
        })
        
        # Update dynamic weights
        self._update_weights(paper, score)
        
        # Update interest vector and check for pivot
        self._update_interest_vector()
        self._detect_pivot()
        
        # Cleanup old history (keep last 100)
        if len(self.reading_history) > 100:
            self.reading_history = self.reading_history[-100:]
    
    def _extract_keywords(self, paper: Dict) -> List[str]:
        """Extract keywords from paper text using simple TF-IDF logic"""
        text = f"{paper['title']} {paper['abstract']}".lower()
        # Simple keyword extraction (remove common words)
        words = re.findall(r'\b[a-z]{4,}\b', text)
        stopwords = {'this', 'that', 'with', 'from', 'they', 'have', 'been', 'were', 'are', 'and', 'for', 'the', 'use', 'using', 'based', 'new', 'show', 'all', 'can', 'our', 'we', 'propose', 'paper', 'present', 'method', 'approach'}
        return [w for w in words if w not in stopwords][:10]
    
    def _update_weights(self, paper: Dict, score: float):
        """Update dynamic category, author, and keyword weights"""
        # Category weight (exponential moving average)
        alpha = 0.3  # Learning rate
        self.category_weights[paper['category']] = (
            (1 - alpha) * self.category_weights[paper['category']] + 
            alpha * score
        )
        
        # Author weights
        for author in paper.get('authors', []):
            self.author_weights[author] += score * 0.1
        
        # Keyword weights
        keywords = self._extract_keywords(paper)
        for kw in keywords:
            self.keyword_weights[kw] += score * 0.5
    
    def _update_interest_vector(self):
        """Compute current interest vector based on recent reading history"""
        if not self.reading_history:
            return
        
        # Weighted average of recent paper vectors
        recent = self.reading_history[-20:]  # Look at last 20 interactions
        
        # Build text corpus weighted by interaction scores
        weighted_texts = []
        weights = []
        
        for interaction in recent:
            paper = self.recommender.get_paper_by_id(interaction['paper_id'])
            if paper:
                text = f"{paper['title']} {paper['abstract']}"
                weighted_texts.append(text)
                weights.append(max(0, interaction['score']))  # Ensure positive
        
        if not weighted_texts:
            return
        
        # Create TF-IDF vector for user interests
        try:
            user_vector = self.recommender.vectorizer.transform(weighted_texts)
            # Weighted average
            self.interest_vector = np.average(
                user_vector.toarray(), 
                axis=0, 
                weights=weights
            )
        except:
            pass
    
    def _detect_pivot(self):
        """
        Detects when user is shifting research direction.
        Uses clustering on recent vs historical interests.
        """
        if len(self.reading_history) < 10:
            return
        
        # Get recent vs older reading patterns
        recent_window = self.reading_history[-10:]
        older_window = self.reading_history[-30:-10] if len(self.reading_history) >= 30 else []
        
        if not older_window:
            return
        
        # Compare category distribution
        recent_cats = Counter([h['category'] for h in recent_window])
        older_cats = Counter([h['category'] for h in older_window])
        
        # Calculate distribution shift using Jensen-Shannon divergence approximation
        all_cats = set(recent_cats.keys()) | set(older_cats.keys())
        recent_vec = np.array([recent_cats.get(c, 0) for c in all_cats])
        older_vec = np.array([older_cats.get(c, 0) for c in all_cats])
        
        # Normalize
        recent_vec = recent_vec / (recent_vec.sum() + 1e-10)
        older_vec = older_vec / (older_vec.sum() + 1e-10)
        
        # KL divergence approximation
        kl_div = np.sum(recent_vec * np.log((recent_vec + 1e-10) / (older_vec + 1e-10)))
        
        # Pivot confidence based on divergence magnitude
        self.pivot_confidence = min(1.0, kl_div / 2.0)  # Normalize to 0-1
        
        # If high confidence pivot detected, record it
        if self.pivot_confidence > 0.6 and not getattr(self, '_pivot_recorded', False):
            self.cluster_history.append({
                'type': 'pivot',
                'from_categories': list(older_cats.keys()),
                'to_categories': list(recent_cats.keys()),
                'confidence': self.pivot_confidence,
                'timestamp': datetime.now()
            })
            self._pivot_recorded = True
            # Reset category weights for new direction
            for cat in older_cats.keys():
                if cat not in recent_cats:
                    self.category_weights[cat] *= 0.3  # Decay old interests
        else:
            self._pivot_recorded = False
    
    def get_recommendations(self, n: int = 5) -> List[Dict]:
        """
        Generate recommendations based on current interests with pivot awareness.
        """
        if self.interest_vector is None:
            # Cold start: diverse sampling across categories
            return self._cold_start_recommendations(n)
        
        # Calculate similarity with all papers
        similarities = cosine_similarity(
            self.interest_vector.reshape(1, -1),
            self.recommender.paper_vectors
        )[0]
        
        # Boost scores based on learned weights
        boosted_scores = []
        for idx, paper in enumerate(self.recommender.papers_db):
            score = similarities[idx]
            
            # Category boost
            cat_boost = self.category_weights.get(paper['category'], 0) * 0.1
            
            # Author boost
            auth_boost = sum(self.author_weights.get(a, 0) for a in paper.get('authors', [])) * 0.05
            
            # Keyword overlap
            paper_kws = set(self._extract_keywords(paper))
            user_top_kws = set([k for k, v in sorted(self.keyword_weights.items(), 
                                                      key=lambda x: x[1], reverse=True)[:20]])
            kw_boost = len(paper_kws & user_top_kws) * 0.1
            
            # Pivot penalty: if pivoting, reduce weight of old categories
            if self.pivot_confidence > 0.5:
                recent_cats = set([h['category'] for h in self.reading_history[-10:]])
                if paper['category'] not in recent_cats:
                    score *= (1 - self.pivot_confidence * 0.8)  # Penalize old direction
            
            final_score = score + cat_boost + auth_boost + kw_boost
            boosted_scores.append((idx, final_score))
        
        # Sort by score, exclude already read
        read_ids = set([h['paper_id'] for h in self.reading_history])
        filtered = [(idx, s) for idx, s in boosted_scores 
                    if self.recommender.papers_db[idx]['id'] not in read_ids]
        filtered.sort(key=lambda x: x[1], reverse=True)
        
        # Add diversity: ensure not all from same category
        recommendations = []
        used_cats = Counter()
        for idx, score in filtered:
            paper = self.recommender.papers_db[idx]
            # Diversity penalty if category overrepresented
            cat_penalty = used_cats[paper['category']] * 0.1
            effective_score = score - cat_penalty
            
            if effective_score > 0 or len(recommendations) < n:
                recommendations.append({
                    **paper,
                    'relevance_score': float(score),
                    'pivot_boost': self.pivot_confidence > 0.5
                })
                used_cats[paper['category']] += 1
            
            if len(recommendations) >= n:
                break
        
        self.last_recommendations = [r['id'] for r in recommendations]
        return recommendations
    
    def _cold_start_recommendations(self, n: int) -> List[Dict]:
        """Diverse recommendations for new users"""
        # Sample from different categories
        cats = list(set(p['category'] for p in self.recommender.papers_db))
        per_cat = n // len(cats) + 1
        
        recs = []
        for cat in cats:
            cat_papers = [p for p in self.recommender.papers_db if p['category'] == cat]
            selected = np.random.choice(len(cat_papers), 
                                      min(per_cat, len(cat_papers)), 
                                      replace=False)
            for i in selected:
                recs.append({**cat_papers[i], 'relevance_score': 0.5, 'cold_start': True})
        
        return recs[:n]
    
    def get_analytics(self) -> Dict:
        """Return user reading analytics and pivot insights"""
        if not self.reading_history:
            return {"status": "new_user"}
        
        cats = Counter([h['category'] for h in self.reading_history])
        total_interactions = sum(abs(h['score']) for h in self.reading_history)
        
        return {
            "total_papers_viewed": len(set(h['paper_id'] for h in self.reading_history)),
            "category_distribution": dict(cats),
            "dominant_category": cats.most_common(1)[0] if cats else None,
            "pivot_confidence": round(self.pivot_confidence, 2),
            "recent_pivot": self.cluster_history[-1] if self.cluster_history else None,
            "learning_stats": {
                "category_weights": dict(self.category_weights),
                "top_keywords": sorted(self.keyword_weights.items(), key=lambda x: x[1], reverse=True)[:10],
                "top_authors": sorted(self.author_weights.items(), key=lambda x: x[1], reverse=True)[:5]
            },
            "current_interests": self._get_current_interests()
        }
    
    def _get_current_interests(self) -> List[str]:
        """Extract human-readable interest labels"""
        if not self.reading_history:
            return []
        
        # Get top keywords from recent reading
        recent_kws = Counter()
        for h in self.reading_history[-10:]:
            recent_kws.update(h['keywords'])
        
        return [kw for kw, _ in recent_kws.most_common(5)]
    
    def to_dict(self) -> dict:
        return {
            'reading_history': self.reading_history,
            'category_weights': dict(self.category_weights),
            'keyword_weights': dict(self.keyword_weights),
            'author_weights': dict(self.author_weights),
            'cluster_history': self.cluster_history
        }
    
    @classmethod
    def from_dict(cls, user_id: str, data: dict, recommender: ResearchRecommender):
        user = cls(user_id, recommender)
        user.reading_history = data.get('reading_history', [])
        user.category_weights = defaultdict(float, data.get('category_weights', {}))
        user.keyword_weights = defaultdict(float, data.get('keyword_weights', {}))
        user.author_weights = defaultdict(float, data.get('author_weights', {}))
        user.cluster_history = data.get('cluster_history', [])
        user._update_interest_vector()
        return user


# Initialize recommender
recommender = ResearchRecommender()
recommender.load()

# ============ ROUTES ============

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/recommendations')
def get_recommendations():
    user_id = request.headers.get('X-User-ID', 'default_user')
    user = recommender.get_user(user_id)
    recs = user.get_recommendations(n=6)
    return jsonify({
        'recommendations': recs,
        'pivot_detected': user.pivot_confidence > 0.6,
        'pivot_confidence': round(user.pivot_confidence, 2)
    })

@app.route('/api/interaction', methods=['POST'])
def record_interaction():
    user_id = request.headers.get('X-User-ID', 'default_user')
    data = request.json
    
    user = recommender.get_user(user_id)
    user.record_interaction(
        paper_id=data['paper_id'],
        action=data['action'],
        metadata=data.get('metadata', {})
    )
    
    # Auto-save periodically
    if len(user.reading_history) % 5 == 0:
        recommender.save()
    
    return jsonify({
        'status': 'recorded',
        'pivot_confidence': round(user.pivot_confidence, 2),
        'current_interests': user._get_current_interests()
    })

@app.route('/api/analytics')
def get_analytics():
    user_id = request.headers.get('X-User-ID', 'default_user')
    user = recommender.get_user(user_id)
    return jsonify(user.get_analytics())

@app.route('/api/papers/<paper_id>')
def get_paper(paper_id):
    paper = recommender.get_paper_by_id(paper_id)
    if paper:
        return jsonify(paper)
    return jsonify({'error': 'Not found'}), 404

@app.route('/api/reset', methods=['POST'])
def reset_user():
    user_id = request.headers.get('X-User-ID', 'default_user')
    if user_id in recommender.users:
        del recommender.users[user_id]
        recommender.save()
    return jsonify({'status': 'reset'})

# ============ TEMPLATES ============
@app.template_filter('fromjson')
def fromjson(value):
    return json.loads(value)

if __name__ == '__main__':
    app.run(debug=True, port=5000)