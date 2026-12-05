import os
import time
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from src.generation import generate
from src.ingest import make_chunks
from src.retrieval import Retriever

load_dotenv(override=False)

st.set_page_config(
    page_title='DocuMind AI',
    page_icon=':material/auto_stories:',
    layout='wide',
)

for _secret_key in ('GEMINI_API_KEY', 'GROQ_API_KEY', 'GEMINI_MODEL', 'GROQ_MODEL', 'EMBED_MODEL', 'RERANK_MODEL'):
    if not os.getenv(_secret_key):
        try:
            _val = st.secrets.get(_secret_key)
            if _val:
                os.environ[_secret_key] = str(_val)
        except Exception:
            pass

DEFAULT_EMBED_MODEL = os.getenv('EMBED_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
DEFAULT_RERANK_MODEL = os.getenv('RERANK_MODEL', 'BAAI/bge-reranker-v2-m3')
SAMPLE_PATH = Path(__file__).resolve().parent / 'data' / 'sample.txt'

SUGGESTIONS = {
    ':blue[:material/summarize:] Summarize key topics': 'Summarize the key topics and rules in the uploaded documents.',
    ':green[:material/fact_check:] Attendance & requirements': 'What is the attendance requirement and any key deadlines?',
    ':violet[:material/schedule:] Timings & limits': 'List any schedules, timings, percentages, or numeric limits mentioned.',
}


def _default_provider() -> str:
    if os.getenv('GEMINI_API_KEY', '').strip():
        return 'Gemini'
    if os.getenv('GROQ_API_KEY', '').strip():
        return 'Groq'
    return 'Extractive'


def _has_env_key(provider_name: str) -> bool:
    if provider_name == 'Gemini':
        return bool(os.getenv('GEMINI_API_KEY', '').strip())
    if provider_name == 'Groq':
        return bool(os.getenv('GROQ_API_KEY', '').strip())
    return True


@st.cache_resource(show_spinner='Loading embedding model…')
def load_encoder(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner='Loading cross-encoder reranker…')
def load_reranker(model_name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, max_length=512)


def _init_state() -> None:
    defaults = {
        'index': None,
        'doc_names': [],
        'messages': [],
        'provider': _default_provider(),
    }
    for state_key, default_val in defaults.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = default_val


def _build_index(file_items: list[tuple[str, bytes]], model_name: str) -> None:
    chunks = make_chunks(file_items)
    st.session_state.index = Retriever(chunks, load_encoder(model_name))
    st.session_state.doc_names = [name for name, _ in file_items]
    st.session_state.messages = []


def _format_chat_export(messages: list[dict]) -> str:
    lines = []
    for msg in messages:
        role = 'User' if msg['role'] == 'user' else 'DocuMind AI'
        lines.append(f'{role}: {msg["content"]}')
        if msg.get('timing'):
            lines.append(f'({msg["timing"]})')
    return '\n\n'.join(lines)


_init_state()

with st.sidebar:
    st.header('Workspace', icon=':material/tune:')

    provider = st.segmented_control(
        'Answer provider',
        ['Gemini', 'Groq', 'Extractive'],
        key='provider',
    ) or 'Extractive'

    api_key = ''
    if provider != 'Extractive':
        env_configured = _has_env_key(provider)
        api_key = st.text_input(
            f'{provider} API key',
            type='password',
            placeholder='Using key from .env' if env_configured else f'Paste {provider} API key',
            key='api_key_input',
        )
        if api_key.strip():
            st.caption(':green-badge[Using sidebar API key]')
        elif env_configured:
            st.caption(':green-badge[Key loaded from .env]')
        else:
            st.caption(':orange-badge[API key required or switch to Extractive]')
    else:
        st.caption(':blue-badge[Offline mode — no API calls]')

    mode = st.selectbox(
        'Retrieval method',
        ['hybrid', 'hybrid+rerank', 'dense', 'bm25'],
        key='retrieval_mode',
        help='Hybrid fuses semantic vectors (Qdrant) and keyword search (BM25) via Reciprocal Rank Fusion.',
    )
    k = st.slider('Retrieved passages', min_value=1, max_value=10, value=5, key='top_k')

    with st.expander('Model settings', icon=':material/memory:'):
        embed_model = st.text_input('Embedding model', value=DEFAULT_EMBED_MODEL, key='embed_model')
        rerank_model = st.text_input('Reranker model', value=DEFAULT_RERANK_MODEL, key='rerank_model')

    st.subheader('Documents', icon=':material/folder_open:')
    uploaded_files = st.file_uploader(
        'Upload documents',
        type=['pdf', 'docx', 'txt', 'md', 'png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        key='file_uploader',
    )

    if st.button('Build document index', type='primary', width='stretch', icon=':material/build:', disabled=not uploaded_files):
        try:
            with st.spinner('Parsing and indexing documents…'):
                _build_index([(f.name, f.getvalue()) for f in uploaded_files], embed_model.strip() or DEFAULT_EMBED_MODEL)
            st.toast(f'Indexed {len(st.session_state.index.chunks)} passages', icon=':material/check_circle:')
        except Exception as exc:
            st.error(f'Indexing failed ({type(exc).__name__}): {exc}', icon=':material/error:')

    if SAMPLE_PATH.exists():
        if st.button('Load sample document', width='stretch', icon=':material/description:', key='sidebar_load_sample'):
            try:
                with st.spinner('Indexing sample.txt…'):
                    _build_index([(SAMPLE_PATH.name, SAMPLE_PATH.read_bytes())], embed_model.strip() or DEFAULT_EMBED_MODEL)
                st.toast('Loaded sample.txt', icon=':material/check_circle:')
            except Exception as exc:
                st.error(f'Sample load failed ({type(exc).__name__}): {exc}', icon=':material/error:')

    with st.container(horizontal=True):
        if st.button('Clear workspace', width='stretch', icon=':material/delete_sweep:', disabled=st.session_state.index is None):
            st.session_state.index = None
            st.session_state.doc_names = []
            st.session_state.messages = []
            st.rerun()

    if st.session_state.messages:
        st.download_button(
            'Export chat',
            data=_format_chat_export(st.session_state.messages),
            file_name='documind_chat.txt',
            mime='text/plain',
            width='stretch',
            icon=':material/download:',
        )

    st.caption('Selected excerpts are sent to the chosen cloud LLM unless Extractive mode is selected.')

# Header
st.title('DocuMind AI', icon=':material/auto_stories:')
st.caption('Hybrid document intelligence · Qdrant + BM25 + RRF · Citation-verified answers')

idx: Retriever | None = st.session_state.index

if idx is None:
    with st.container(border=True):
        st.subheader('Get started with your documents', icon=':material/upload_file:')
        st.markdown(
            'Upload **PDF**, **DOCX**, **TXT**, **Markdown**, or **scanned images** in the sidebar and click '
            '**Build document index** — or test immediately with the bundled sample policy document.'
        )
        col_left, col_right = st.columns([2, 1], vertical_alignment='center')
        with col_left:
            st.markdown(
                ':blue-badge[Hybrid Search] :green-badge[Grounded Citations] :gray-badge[In-Memory Privacy]'
            )
        with col_right:
            if SAMPLE_PATH.exists() and st.button(
                'Try sample document',
                type='primary',
                width='stretch',
                icon=':material/play_arrow:',
                key='main_load_sample',
            ):
                try:
                    with st.spinner('Indexing sample.txt…'):
                        _build_index([(SAMPLE_PATH.name, SAMPLE_PATH.read_bytes())], embed_model.strip() or DEFAULT_EMBED_MODEL)
                    st.rerun()
                except Exception as exc:
                    st.error(f'Failed to load sample ({type(exc).__name__}): {exc}', icon=':material/error:')
else:
    # KPI metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Passages indexed', len(idx.chunks), border=True, height='stretch')
    m2.metric('Documents loaded', len(st.session_state.doc_names), border=True, height='stretch')
    m3.metric('Retrieval mode', mode, border=True, height='stretch')
    m4.metric('Answer provider', provider, border=True, height='stretch')

    if st.session_state.doc_names:
        st.caption(f'Active files: {", ".join(st.session_state.doc_names)}')

    # Replay conversation history
    for msg in st.session_state.messages:
        avatar = None if msg['role'] == 'user' else ':material/smart_toy:'
        with st.chat_message(msg['role'], avatar=avatar):
            st.markdown(msg['content'])
            if msg.get('timing'):
                st.caption(msg['timing'])
            hits = msg.get('hits') or []
            if hits:
                with st.expander(f'Retrieved evidence ({len(hits)} passages)', icon=':material/article:'):
                    for i, c in enumerate(hits, 1):
                        page_label = f'Page {c.page}' if c.page else 'Page unavailable'
                        st.markdown(f'**[{i}] {c.source} — {page_label}**')
                        st.text(c.text)

    # Chat input and suggestion chips
    prompt = st.chat_input('Ask a question about your documents…', submit_mode='disable')

    if not st.session_state.messages:
        suggestions_slot = st.empty()
        selected = suggestions_slot.pills(
            'Suggested questions',
            list(SUGGESTIONS.keys()),
            label_visibility='collapsed',
            key='suggestion_pills',
        )
        if selected:
            prompt = SUGGESTIONS[selected]
        if prompt:
            suggestions_slot.empty()

    if prompt:
        st.session_state.messages.append({'role': 'user', 'content': prompt})
        with st.chat_message('user'):
            st.markdown(prompt)

        with st.chat_message('assistant', avatar=':material/smart_toy:'):
            try:
                with st.status(':shimmer[Searching documents & generating answer…]', type='compact') as status:
                    t0 = time.perf_counter()
                    rerank_model_obj = (
                        load_reranker(rerank_model.strip() or DEFAULT_RERANK_MODEL)
                        if mode == 'hybrid+rerank'
                        else None
                    )
                    hits = idx.search(prompt, mode, k, rerank_model_obj)
                    retrieval_s = time.perf_counter() - t0
                    answer = generate(prompt, hits, provider, api_key.strip() or None)
                    total_s = time.perf_counter() - t0
                    status.update(
                        label=f'Retrieved {len(hits)} passages in {retrieval_s:.2f}s · Total {total_s:.2f}s',
                        state='complete',
                    )
                st.markdown(answer)
                timing_text = f'Provider: {provider} · Mode: {mode} · Retrieval: {retrieval_s:.2f}s · Total: {total_s:.2f}s'
                st.caption(timing_text)
                if hits:
                    with st.expander(f'Retrieved evidence ({len(hits)} passages)', icon=':material/article:'):
                        for i, c in enumerate(hits, 1):
                            page_label = f'Page {c.page}' if c.page else 'Page unavailable'
                            st.markdown(f'**[{i}] {c.source} — {page_label}**')
                            st.text(c.text)
                st.session_state.messages.append(
                    {'role': 'assistant', 'content': answer, 'hits': hits, 'timing': timing_text}
                )
            except Exception as exc:
                err_msg = f'Answer generation failed ({type(exc).__name__}): {exc}'
                st.error(err_msg, icon=':material/error:')
                st.session_state.messages.append(
                    {'role': 'assistant', 'content': err_msg, 'hits': [], 'timing': ''}
                )
