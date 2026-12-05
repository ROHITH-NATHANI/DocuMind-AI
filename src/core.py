from dataclasses import dataclass
import re
import math
from collections import defaultdict

@dataclass(frozen=True)
class Chunk:
    id: int
    text: str
    source: str
    page: int | None = None

def tokenize(text):
    return re.findall(r'\w+', text.lower())

def rrf(*rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(dict.fromkeys(ranking), 1):
            scores[idx] += 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))

def metrics(ranking, relevant, k=5):
    if k < 1: raise ValueError('k must be positive')
    relevant = set(relevant)
    hits = [int(i in relevant) for i in list(dict.fromkeys(ranking))[:k]]
    ideal = sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
    return {'precision':sum(hits)/k, 'recall':sum(hits)/len(relevant) if relevant else 0,
            'mrr':next((1/(i+1) for i,h in enumerate(hits) if h),0),
            'ndcg':sum(h/math.log2(i+2) for i,h in enumerate(hits))/ideal if ideal else 0}

def context_for(chunks):
    return '\n\n'.join(f'[{i}] {c.source} | '+(f'page {c.page}' if c.page else 'page unavailable')+'\n'+c.text for i,c in enumerate(chunks,1))

def valid_citations(answer, n):
    ids = [int(x) for x in re.findall(r'\[(\d+)\]',answer)]
    return bool(ids) and all(1 <= i <= n for i in ids)
