import os,time
import streamlit as st
from dotenv import load_dotenv
from src.ingest import make_chunks
from src.retrieval import Retriever
from src.generation import generate
load_dotenv()
st.set_page_config(page_title='DocuMind AI',page_icon='📚',layout='wide')
@st.cache_resource
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(os.getenv('EMBED_MODEL','BAAI/bge-m3'))
@st.cache_resource
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(os.getenv('RERANK_MODEL','BAAI/bge-reranker-v2-m3'),max_length=512)
st.title('DocuMind AI')
st.caption('Document intelligence · Hybrid retrieval · Evidence-grounded answers')
with st.sidebar:
    st.header('Workspace')
    provider=st.selectbox('Answer provider',['Groq','Gemini','Extractive'])
    key=st.text_input('API key (optional if .env configured)',type='password') if provider!='Extractive' else None
    mode=st.selectbox('Retrieval method',['hybrid','hybrid+rerank','dense','bm25'])
    k=st.slider('Retrieved passages',1,10,5)
    files=st.file_uploader('Upload documents',type=['pdf','docx','txt','png','jpg','jpeg'],accept_multiple_files=True)
    if st.button('Build document index',type='primary',disabled=not files):
        st.session_state.pop('index',None);st.session_state.pop('history',None)
        try:
            with st.spinner('Parsing and indexing documents…'):
                chunks=make_chunks([(f.name,f.getvalue()) for f in files]);st.session_state.index=Retriever(chunks,encoder())
            st.success(f'Indexed {len(chunks)} passages')
        except Exception as e: st.error(f'Indexing failed: {type(e).__name__}. Check format, dependencies and model downloads.')
    if st.button('Clear workspace'):
        st.session_state.pop('index',None);st.session_state.pop('history',None);st.rerun()
    st.caption('Selected excerpts are sent to the chosen cloud LLM. Do not upload confidential material without permission.')
if 'index' not in st.session_state:
    st.info('Upload documents and build the index. First run downloads the pretrained models.')
    st.stop()
idx=st.session_state.index
c1,c2,c3=st.columns(3)
c1.metric('Passages',len(idx.chunks));c2.metric('Documents',len({c.source for c in idx.chunks.values()}));c3.metric('Retrieval',mode)
question=st.text_input('Ask a question about your documents')
if st.button('Ask',disabled=not question.strip()):
    try:
        start=time.perf_counter()
        hits=idx.search(question,mode,k,reranker() if mode=='hybrid+rerank' else None)
        elapsed=time.perf_counter()-start
        answer=generate(question,hits,provider,key or None)
        st.session_state.setdefault('history',[]).append((question,answer,hits,elapsed,time.perf_counter()-start))
    except Exception as e: st.error(f'Request failed: {type(e).__name__}. Check API key, model availability and network.')
for q,a,hits,rt,total in reversed(st.session_state.get('history',[])):
    st.subheader(q);st.write(a);st.caption(f'Retrieval {rt:.2f}s · Total {total:.2f}s')
    with st.expander('Retrieved evidence'):
        for i,c in enumerate(hits,1):
            st.markdown(f'**[{i}] {c.source} — {"Page "+str(c.page) if c.page else "Page unavailable"}**');st.text(c.text)
