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

def test_app_onboarding_and_extractive_qa():
    import pytest
    pytest.importorskip('streamlit')
    pytest.importorskip('llama_index.core')
    pytest.importorskip('qdrant_client')
    pytest.importorskip('rank_bm25')
    pytest.importorskip('sentence_transformers')
    from pathlib import Path
    from unittest.mock import patch
    import numpy as np
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class DummyEncoder:
        def __init__(self, *args, **kwargs):
            pass
        def encode(self, texts, **kwargs):
            if isinstance(texts, str):
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)
            return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    app_path = Path(__file__).resolve().parents[1] / 'app.py'
    st.cache_resource.clear()
    with patch('sentence_transformers.SentenceTransformer', DummyEncoder):
        at = AppTest.from_file(app_path, default_timeout=20).run()
        assert not at.exception
        assert any('Get started' in s.value for s in at.subheader)

        at.button(key='main_load_sample').click().run()
        assert not at.exception
        assert len(at.metric) == 4
        assert at.metric[0].value == '1'

        at.segmented_control(key='provider').set_value('Extractive').run()
        at.chat_input[0].set_value('What is the attendance requirement?').run()
        assert not at.exception
        assert any('75 percent' in m.value for m in at.markdown)
    st.cache_resource.clear()


def test_ingest_lookup_error_fallback():
    import pytest
    pytest.importorskip('llama_index.core')
    from unittest.mock import patch
    from src.ingest import make_chunks

    with patch(
        'llama_index.core.node_parser.text.utils.split_by_sentence_tokenizer_internal',
        side_effect=LookupError('missing punkt'),
    ):
        chunks = make_chunks([('note.txt', b'First sentence. Second sentence.')], size=20, overlap=0)
        assert len(chunks) >= 1
        assert 'First sentence.' in chunks[0].text
