from src.core import Chunk,rrf,metrics,valid_citations,context_for
from src.generation import generate,ABSTAIN

def test_fusion(): assert rrf([1,2],[2,3])[0]==2

def test_metrics():
    m=metrics([1,3,2],{1,2},3)
    assert m['recall']==1 and m['mrr']==1 and m['precision']==2/3

def test_duplicates(): assert metrics([1,1],{1},2)['precision']==0.5

def test_citations():
    assert valid_citations('Answer [1]',1)
    assert not valid_citations('Answer [2]',1)
    assert not valid_citations('Answer',1)

def test_context(): assert 'page 3' in context_for([Chunk(0,'text','a.pdf',3)])

def test_empty(): assert generate('q',[])==ABSTAIN

def test_extractive(): assert '[1] evidence' in generate('q',[Chunk(0,'evidence','a.txt')],'Extractive')
