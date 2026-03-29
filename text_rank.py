#!/usr/bin/env python3
"""text_rank - TextRank algorithm for keyword/sentence extraction."""
import re, sys, math

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())

def sentences(text):
    return [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 10]

def similarity(s1, s2):
    w1 = set(tokenize(s1))
    w2 = set(tokenize(s2))
    if not w1 or not w2:
        return 0
    return len(w1 & w2) / (math.log(len(w1)) + math.log(len(w2)) + 1)

def textrank(items, sim_fn, damping=0.85, iterations=30):
    n = len(items)
    if n == 0:
        return []
    # Build similarity matrix
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            s = sim_fn(items[i], items[j])
            matrix[i][j] = s
            matrix[j][i] = s
    
    scores = [1.0 / n] * n
    for _ in range(iterations):
        new_scores = [0.0] * n
        for i in range(n):
            s = 0
            for j in range(n):
                if i == j:
                    continue
                total_j = sum(matrix[j])
                if total_j > 0:
                    s += matrix[j][i] / total_j * scores[j]
            new_scores[i] = (1 - damping) / n + damping * s
        scores = new_scores
    
    return scores

def extract_keywords(text, top_n=10, window=4):
    words = tokenize(text)
    stopwords = {"the","a","an","is","are","was","were","be","been","being",
                 "have","has","had","do","does","did","will","would","could",
                 "should","may","might","shall","can","to","of","in","for",
                 "on","with","at","by","from","as","into","about","and","or",
                 "but","not","this","that","it","its","i","you","he","she","we",
                 "they","them","their","my","your","his","her","our","what","which"}
    filtered = [w for w in words if w not in stopwords and len(w) > 2]
    
    # Build co-occurrence graph
    vocab = list(set(filtered))
    idx = {w: i for i, w in enumerate(vocab)}
    n = len(vocab)
    if n == 0:
        return []
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(len(filtered)):
        for j in range(i+1, min(i+window, len(filtered))):
            a, b = idx[filtered[i]], idx[filtered[j]]
            matrix[a][b] += 1
            matrix[b][a] += 1
    
    scores = textrank(vocab, lambda a, b: matrix[idx.get(a,0)][idx.get(b,0)])
    ranked = sorted(zip(vocab, scores), key=lambda x: -x[1])
    return [(w, round(s, 4)) for w, s in ranked[:top_n]]

def extract_sentences(text, top_n=3):
    sents = sentences(text)
    if not sents:
        return []
    scores = textrank(sents, similarity)
    ranked = sorted(zip(sents, scores), key=lambda x: -x[1])
    return [(s, round(sc, 4)) for s, sc in ranked[:top_n]]

def test():
    text = """Natural language processing is a field of computer science and artificial intelligence.
    It deals with the interaction between computers and humans using natural language.
    The ultimate objective of NLP is to read and understand human languages.
    Natural language processing enables computers to process large amounts of text data.
    Many techniques in NLP use machine learning to derive meaning from human language."""
    
    kw = extract_keywords(text, top_n=5)
    assert len(kw) >= 3
    keywords = [w for w, s in kw]
    assert "language" in keywords or "natural" in keywords
    
    sents = extract_sentences(text, top_n=2)
    assert len(sents) == 2
    assert all(len(s) > 10 for s, _ in sents)
    
    # Edge cases
    assert extract_keywords("") == []
    assert extract_sentences("short") == []
    
    print(f"Keywords: {keywords[:5]}")
    print(f"Top sentence: {sents[0][0][:60]}...")
    print("All tests passed!")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test()
    elif len(sys.argv) > 1:
        text = open(sys.argv[1]).read() if os.path.isfile(sys.argv[1]) else " ".join(sys.argv[1:])
        print("Keywords:")
        for w, s in extract_keywords(text):
            print(f"  {w}: {s}")
        print("\nTop sentences:")
        for s, sc in extract_sentences(text):
            print(f"  [{sc}] {s}")
    else:
        print("Usage: text_rank.py <text_or_file>")
