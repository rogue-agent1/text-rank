#!/usr/bin/env python3
"""text_rank - TextRank algorithm for keyword extraction and summarization."""
import sys, re, math
from collections import Counter

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())

def sentences(text):
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

def co_occurrence_graph(tokens, window=4):
    graph = {}
    for i, t in enumerate(tokens):
        if t not in graph:
            graph[t] = Counter()
        for j in range(max(0, i-window), min(len(tokens), i+window+1)):
            if i != j:
                graph[t][tokens[j]] += 1
    return graph

def textrank(graph, d=0.85, iterations=30):
    scores = {node: 1.0 for node in graph}
    for _ in range(iterations):
        new_scores = {}
        for node in graph:
            s = 0.0
            for neighbor, weight in graph[node].items():
                if neighbor in graph:
                    total_weight = sum(graph[neighbor].values())
                    if total_weight > 0:
                        s += scores.get(neighbor, 1) * weight / total_weight
            new_scores[node] = (1 - d) + d * s
        scores = new_scores
    return scores

def extract_keywords(text, top_k=5):
    tokens = tokenize(text)
    stop = {"the","a","an","is","are","was","were","be","in","on","at","to","for","of","and","or","but","it","this","that","with","as","by","from"}
    tokens = [t for t in tokens if t not in stop and len(t) > 2]
    graph = co_occurrence_graph(tokens)
    scores = textrank(graph)
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

def summarize(text, num_sentences=2):
    sents = sentences(text)
    if len(sents) <= num_sentences:
        return sents
    # build sentence similarity graph
    sent_tokens = [set(tokenize(s)) for s in sents]
    graph = {}
    for i in range(len(sents)):
        graph[i] = Counter()
        for j in range(len(sents)):
            if i != j:
                inter = len(sent_tokens[i] & sent_tokens[j])
                denom = math.log(len(sent_tokens[i]) + 1) + math.log(len(sent_tokens[j]) + 1)
                if denom > 0:
                    graph[i][j] = inter / denom
    scores = textrank(graph)
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:num_sentences]
    indices = sorted(i for i, _ in ranked)
    return [sents[i] for i in indices]

def test():
    text = "Machine learning is a subset of artificial intelligence. Deep learning uses neural networks. Natural language processing handles text data. Computer vision processes images. All are important fields of AI research."
    kw = extract_keywords(text, top_k=3)
    assert len(kw) == 3
    assert any("learning" in k for k, _ in kw)
    summary = summarize(text, 2)
    assert len(summary) == 2
    assert all(isinstance(s, str) for s in summary)
    print("OK: text_rank")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test()
    else:
        print("Usage: text_rank.py test")
