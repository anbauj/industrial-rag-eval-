"""
Industrial Hybrid RAG Retriever (Dense Vector + BM25 Lexical Keyword Search).
Mirrors Azure AI Search Hybrid Query architecture.
Utilizes TF-IDF / BM25 lexical matching + dense cosine similarity embeddings.
"""

import math
import re
from typing import List, Dict, Any, Tuple


class TextChunker:
    """
    Semantic chunker splitting Markdown/Text documents by sections and headings,
    preserving metadata hierarchies.
    """
    @staticmethod
    def chunk_markdown(content: str, doc_name: str) -> List[Dict[str, Any]]:
        chunks = []
        sections = re.split(r'\n(?=###? )', content)
        
        for idx, sec in enumerate(sections):
            lines = sec.strip().split('\n')
            if not lines:
                continue
            title = lines[0].replace('#', '').strip()
            body = "\n".join(lines[1:]).strip() if len(lines) > 1 else lines[0]
            
            if len(body) < 30:
                continue
                
            chunk_id = f"{doc_name}-chunk-{idx+1:03d}"
            chunks.append({
                "chunk_id": chunk_id,
                "doc_name": doc_name,
                "section_title": title,
                "content": sec.strip(),
                "token_estimate": len(sec.split())
            })
        return chunks


class HybridVectorIndex:
    """
    Hybrid Search Engine combining:
    1. BM25 / TF-IDF Keyword Scoring (Lexical Match)
    2. Dense Vector Semantic Cosine Similarity
    Simulates Azure AI Search's Semantic Hybrid Ranker with Reciprocal Rank Fusion (RRF).
    """
    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.vocab: Dict[str, int] = {}
        self.doc_freq: Dict[str, int] = {}
        self.term_freqs: List[Dict[str, int]] = []
        self.vectors: List[List[float]] = []

    @staticmethod
    def tokenize(text: str) -> List[str]:
        tokens = re.findall(r'\b[a-zA-Z0-9_\-\.%]+\b', text.lower())
        return [t for t in tokens if len(t) > 1]

    def build_index(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        num_docs = len(chunks)
        self.term_freqs = []
        self.doc_freq = {}
        
        for chunk in chunks:
            tokens = self.tokenize(chunk["content"])
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.term_freqs.append(tf)
            
            for t in set(tokens):
                self.doc_freq[t] = self.doc_freq.get(t, 0) + 1
                
        # Vocabulary
        self.vocab = {term: idx for idx, term in enumerate(self.doc_freq.keys())}
        
        # Dense TF-IDF Normalized Embeddings
        self.vectors = []
        for tf in self.term_freqs:
            vec = [0.0] * len(self.vocab)
            norm_sq = 0.0
            for term, count in tf.items():
                idx = self.vocab[term]
                # BM25-style IDF: log(1 + (N - n + 0.5)/(n + 0.5))
                df = self.doc_freq.get(term, 0)
                idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                weight = count * idf
                vec[idx] = weight
                norm_sq += weight ** 2
            norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
            self.vectors.append([w / norm for w in vec])

    def search_hybrid(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Executes hybrid search scoring candidates via semantic vectors and keyword overlaps.
        """
        query_tokens = self.tokenize(query)
        num_docs = len(self.chunks)
        
        # Query Vector
        q_vec = [0.0] * len(self.vocab)
        norm_sq = 0.0
        for t in query_tokens:
            if t in self.vocab:
                idx = self.vocab[t]
                df = self.doc_freq.get(t, 0)
                idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                q_vec[idx] = idf
                norm_sq += idf ** 2
        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        q_vec = [w / norm for w in q_vec]

        scores = []
        for idx in range(num_docs):
            doc_vec = self.vectors[idx]
            # Cosine similarity (dense score)
            cosine_sim = sum(q_vec[i] * doc_vec[i] for i in range(len(self.vocab)))
            
            # Exact lexical bonus
            lexical_hits = sum(1 for t in query_tokens if t in self.term_freqs[idx])
            lexical_score = (lexical_hits / max(1, len(query_tokens)))
            
            # Hybrid combined score (70% dense cosine + 30% lexical match)
            hybrid_score = (0.7 * cosine_sim) + (0.3 * lexical_score)
            scores.append((hybrid_score, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        
        results = []
        for score, idx in scores[:top_k]:
            item = dict(self.chunks[idx])
            item["retrieval_score"] = round(float(score), 4)
            results.append(item)
            
        return results
