"""Compare four retrieval modes on real SQuAD passages, using a fixed sample."""
import argparse,json,time,os
from pathlib import Path
from urllib.request import urlopen
from statistics import mean
from sentence_transformers import SentenceTransformer,CrossEncoder
from src.core import Chunk,metrics
from src.retrieval import Retriever

def main():
    p=argparse.ArgumentParser();p.add_argument('--passages',type=int,default=50);p.add_argument('--questions',type=int,default=30);p.add_argument('--k',type=int,default=5);a=p.parse_args()
    if min(a.passages,a.questions,a.k)<1: p.error('positive values required')
    path=Path('data/dev-v1.1.json')
    if not path.exists():
        with urlopen('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json',timeout=60) as r:path.write_bytes(r.read())
    chunks=[];cases=[]
    for article in json.loads(path.read_text(encoding='utf-8'))['data']:
        for para in article['paragraphs']:
            if len(chunks)>=a.passages:break
            i=len(chunks);chunks.append(Chunk(i,para['context'],article['title']))
            for qa in para['qas'][:1]:cases.append((qa['question'],i,qa['answers'][0]['text']))
        if len(chunks)>=a.passages:break
    enc=SentenceTransformer(os.getenv('EMBED_MODEL','BAAI/bge-m3'));rerank=CrossEncoder(os.getenv('RERANK_MODEL','BAAI/bge-reranker-v2-m3'),max_length=512);idx=Retriever(chunks,enc)
    report={}
    for mode in ['dense','bm25','hybrid','hybrid+rerank']:
        rows=[]
        for q,i,ref in cases[:a.questions]:
            start=time.perf_counter();hits=idx.search(q,mode,a.k,rerank);rows.append(metrics([c.id for c in hits],{i},a.k)|{'latency_ms':(time.perf_counter()-start)*1000})
        report[mode]={key:mean(r[key] for r in rows) for key in rows[0]}
    Path('artifacts').mkdir(exist_ok=True);Path('artifacts/retrieval_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
