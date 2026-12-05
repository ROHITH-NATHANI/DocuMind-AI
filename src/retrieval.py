import os
from src.core import tokenize,rrf

class Retriever:
    def __init__(self,chunks,encoder):
        from qdrant_client import QdrantClient,models
        from rank_bm25 import BM25Okapi
        if not chunks: raise ValueError('No text extracted from documents')
        self.chunks={c.id:c for c in chunks}; self.encoder=encoder
        self.ids=list(self.chunks)
        self.bm25=BM25Okapi([tokenize(c.text) or ['empty'] for c in chunks])
        vectors=encoder.encode([c.text for c in chunks],normalize_embeddings=True,show_progress_bar=False)
        self.db=QdrantClient(':memory:')
        self.db.create_collection('docs',vectors_config=models.VectorParams(size=len(vectors[0]),distance=models.Distance.COSINE))
        self.db.upsert('docs',[models.PointStruct(id=c.id,vector=v.tolist(),payload={'source':c.source,'page':c.page,'text':c.text}) for c,v in zip(chunks,vectors)])
    def search(self,q,mode='hybrid',k=5,reranker=None):
        n=min(max(k*4,20),len(self.ids))
        dense=[]; sparse=[]
        if mode!='bm25':
            v=self.encoder.encode(q,normalize_embeddings=True).tolist()
            dense=[p.id for p in self.db.query_points('docs',query=v,limit=n).points]
        if mode!='dense':
            scores=self.bm25.get_scores(tokenize(q))
            sparse=[self.ids[i] for i in sorted(range(len(scores)),key=lambda i:-scores[i])[:n]]
        ids=rrf(dense,sparse) if mode.startswith('hybrid') else (dense or sparse)
        if mode=='hybrid+rerank':
            if reranker is None: raise ValueError('Reranker required')
            scores=reranker.predict([(q,self.chunks[i].text) for i in ids])
            ids=[i for i,_ in sorted(zip(ids,scores),key=lambda p:-float(p[1]))]
        return [self.chunks[i] for i in ids[:k]]
