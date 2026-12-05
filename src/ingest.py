from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
from src.core import Chunk

def parse_file(name, data):
    suffix = Path(name).suffix.lower()
    if suffix == '.txt':
        return [(None,data.decode('utf-8-sig'))]
    if suffix not in {'.pdf','.docx','.png','.jpg','.jpeg'}:
        raise ValueError('Unsupported file format')
    from docling.document_converter import DocumentConverter
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/('document'+suffix)
        path.write_bytes(data)
        doc = DocumentConverter().convert(path).document
        pages = defaultdict(list)
        for item,_ in doc.iterate_items():
            prov = getattr(item,'prov',[]) or []
            page = prov[0].page_no if prov else None
            if hasattr(item,'export_to_markdown') and getattr(item,'data',None) is not None:
                text = item.export_to_markdown(doc=doc)
            else:
                text = getattr(item,'text','')
            if text and text.strip(): pages[page].append(text)
        return [(p,'\n\n'.join(parts)) for p,parts in pages.items()]

def make_chunks(files, size=384, overlap=48):
    from llama_index.core.node_parser import SentenceSplitter
    splitter=SentenceSplitter(chunk_size=size,chunk_overlap=overlap)
    chunks=[]
    for name,data in files:
        for page,text in parse_file(name,data):
            for part in splitter.split_text(text):
                if part.strip(): chunks.append(Chunk(len(chunks),part,Path(name).name,page))
    return chunks
