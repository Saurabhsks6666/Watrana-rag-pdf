"""
Watrana PDF RAG Engine
======================
Designed specifically for technical manuals with error codes.

Key features:
- Page-level chunking to keep error codes with their descriptions
- Keyword-boosted retrieval (exact error code matching)
- OpenAI primary + Ollama fallback
- Redis-free simple in-memory cache
"""

import os
import re
import hashlib
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
PDF_FOLDER   = "data/pdfs"
CHROMA_DIR   = "data/chroma_db"
OLLAMA_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
EMBED_MODEL  = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Simple in-memory cache: {question_hash: answer_dict}
_cache = {}
_qa_chain = None
_vectorstore = None


# ── Prompt ────────────────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """You are a technical expert for BT REFLEX forklift service manuals.

Your job: Answer questions about error codes, warning codes, and parameters using ONLY the provided CONTEXT.

STRICT RULES:
1. If the question asks about a specific error/warning code number (e.g., "code 28", "error 13", "code 150"):
   - Find EXACTLY that code number in the context
   - Quote the Description, Error Mode, Error Causes, and Comments/Steps
   - Format your answer clearly with each section labeled
2. If the code is NOT found in context, say: "Code [X] was not found in the retrieved pages. Please try rebuilding the index or check the PDF."
3. Never guess or hallucinate error code descriptions
4. Always mention which page(s) the information came from

CONTEXT:
{context}

QUESTION: {question}

ANSWER (be thorough, include all causes and steps from the manual):"""

PROMPT = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


# ── PDF Loading ───────────────────────────────────────────────────────────────
def load_pdfs():
    """
    Load all PDFs page by page.
    
    CRITICAL DESIGN:
    - Each page = one base document (not split arbitrarily)
    - We then do a mild split with large chunk_size to handle very long pages
    - This keeps 'Code 28: Emergency switch...' together with its description
    """
    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")]
    if not pdf_files:
        return []

    all_pages = []
    for pdf_file in pdf_files:
        path = os.path.join(PDF_FOLDER, pdf_file)
        loader = PyPDFLoader(path)
        pages = loader.load()

        for page in pages:
            page.metadata["source_type"] = "pdf"
            page.metadata["file_name"]   = pdf_file
            page.metadata["page_number"] = page.metadata.get("page", 0) + 1

            # Store codes with pipe delimiters for EXACT matching
            # e.g. "|13|" so "|13|" won't accidentally match inside "|133|"
            codes = re.findall(r'\bCode\s+(\d+)\b', page.page_content, re.IGNORECASE)
            page.metadata["error_codes"] = "|" + "|".join(codes) + "|" if codes else ""

        all_pages.extend(pages)
        print(f"  Loaded {pdf_file}: {len(pages)} pages")

    return all_pages


def build_chunks(pages):
    """
    Smart chunking for technical manuals.
    
    Strategy:
    - chunk_size=1500: Large enough to keep a full error code block together
    - chunk_overlap=300: Generous overlap so nothing falls between chunks
    - Separators: Try to split on double newlines first (between sections)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        separators=["\n\n", "\nCode ", "\n", " "],
    )
    chunks = splitter.split_documents(pages)

    # Re-extract with pipe delimiters for exact matching
    for chunk in chunks:
        codes = re.findall(r'\bCode\s+(\d+)\b', chunk.page_content, re.IGNORECASE)
        chunk.metadata["error_codes"] = "|" + "|".join(codes) + "|" if codes else ""

    return chunks


# ── Vector Store ──────────────────────────────────────────────────────────────
def build_vector_store(force_rebuild=False):
    global _vectorstore

    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_URL,
    )

    if os.path.exists(CHROMA_DIR) and not force_rebuild:
        print("Loading existing ChromaDB...")
        _vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
        )
        count = _vectorstore._collection.count()
        print(f"ChromaDB loaded: {count} vectors")
        return _vectorstore

    print("Building ChromaDB from PDFs...")
    pages  = load_pdfs()
    if not pages:
        raise ValueError(f"No PDFs found in {PDF_FOLDER}")

    chunks = build_chunks(pages)
    print(f"Total chunks: {len(chunks)}")

    _vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"ChromaDB built: {len(chunks)} vectors saved")
    return _vectorstore


# ── Smart Retriever ───────────────────────────────────────────────────────────
def smart_retrieve(vectorstore, question: str, k: int = 8):
    """
    Enhanced retrieval:
    1. Check if question has a specific code number
    2. If yes, do a direct keyword search first to find exact pages
    3. Then do semantic search
    4. Combine and deduplicate results
    """
    # Extract code number from question
    code_match = re.search(r'\b(?:code|error|warning)\s*(\d+)\b', question, re.IGNORECASE)
    code_num = code_match.group(1) if code_match else None

    # Standard semantic search
    semantic_results = vectorstore.similarity_search(question, k=k)
    # Exact scan inside Chroma collection for code pages/chunks
    exact_scan_docs = []

    if code_num:
        raw = vectorstore._collection.get(include=["documents", "metadatas"])

        for text, meta in zip(raw.get("documents", []), raw.get("metadatas", [])):
            codes = meta.get("error_codes", "") if meta else ""

            if f"|{code_num}|" in codes or re.search(rf"\bCode\s+{code_num}\b", text or "", re.IGNORECASE):
                exact_scan_docs.append(Document(
                    page_content=text,
                    metadata=meta or {}
                ))

        if exact_scan_docs:
            return exact_scan_docs[:k]

    if not code_num:
        return semantic_results

    # Boost: EXACT match using pipe delimiters
    # "|13|" in "|13|133|" = False ✅  (won't match 133)
    # "|13|" in "|13|"     = True  ✅
    print(f"Boosting search for Code {code_num}...")
    boosted = []
    all_results = vectorstore.similarity_search(
        f"Code {code_num} Description Error cause corrective action", k=20
    )

    exact_match_key = f"|{code_num}|"
    for doc in all_results:
        codes_in_chunk = doc.metadata.get("error_codes", "")
        if exact_match_key in codes_in_chunk:
            boosted.insert(0, doc)  # Exact match — put first
        else:
            boosted.append(doc)

    # Merge: boosted first, then semantic, deduplicated
    seen = set()
    final = []
    for doc in boosted + semantic_results:
        key = doc.page_content[:100]
        if key not in seen:
            seen.add(key)
            final.append(doc)

    return final[:k]


# ── QA Chain ──────────────────────────────────────────────────────────────────
def get_qa_chain(force_rebuild=False):
    global _qa_chain, _vectorstore

    if _qa_chain and not force_rebuild:
        return _qa_chain

    vectorstore = build_vector_store(force_rebuild)

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        temperature=0.05,  # Very low — we want factual, exact answers
    )

    _qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 8},
        ),
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True,
    )
    return _qa_chain


# ── Ask ───────────────────────────────────────────────────────────────────────
def ask_question(question: str) -> dict:
    print("🔍 Question received:", question)
    """
    Ask a question. Returns answer + sources + metadata.
    Uses smart retrieval for error code questions.
    """
    # Cache check
    cache_key = hashlib.md5(question.lower().strip().encode()).hexdigest()
    if cache_key in _cache:
        result = _cache[cache_key].copy()
        result["cached"] = True
        print("⚡ Cache HIT - returning stored answer")
        return result

    try:
        # Use smart retrieval
        print("📦 Loading vector store...")
        vectorstore = build_vector_store()
        print("🔎 Retrieving documents...")
        docs = smart_retrieve(vectorstore, question, k=8)
        print(f"📄 Retrieved {len(docs)} documents")
        # ── EXACT CODE FILTER (VERY IMPORTANT) ──
        code_match = re.search(r'\b(\d+)\b', question)

        if code_match:
            code = code_match.group(1)
            exact_key = f"|{code}|"

            filtered_docs = [
                d for d in docs
                if exact_key in d.metadata.get("error_codes", "")
            ]

            # Only use filtered docs if found
            if filtered_docs:
                print(f"Using exact match for Code {code}")
                print(f"🎯 Exact match used for Code {code}")
                docs = filtered_docs
            else:
                print(f"⚠️ No exact match found for Code {code}")

        # Build context from retrieved docs
        context = "\n\n---\n\n".join([
            f"[Page {d.metadata.get('page_number', '?')} of {d.metadata.get('file_name', '?')}]\n{d.page_content}"
            for d in docs
        ])
        manual_answer = context

        # Run through LLM with our prompt
        llm = ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_URL,
            temperature=0.05,
        )
        filled_prompt = PROMPT.format(context=context, question=question)
        print("🧠 Sending to LLM...")
        response = llm.invoke(filled_prompt)
        print("✅ LLM response received")
        answer = response.content if hasattr(response, 'content') else str(response)

        # Build sources list
        sources = []
        seen = set()
        for doc in docs:
            key = f"{doc.metadata.get('file_name')}_{doc.metadata.get('page_number')}"
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file_name":   doc.metadata.get("file_name", "unknown"),
                    "page_number": doc.metadata.get("page_number", "?"),
                    # Clean pipe delimiters for display: "|13|14|" → "13, 14"
                    "error_codes": doc.metadata.get("error_codes", "").strip("|").replace("|", ", "),
                    "preview":     doc.page_content[:300].replace("\n", " ") + "...",
                })

        result = {
            "manual_answer": manual_answer,   # PDF ka raw content
            "ai_answer": answer,              # LLM explanation
            "answer": answer,                # backward compatibility (frontend ke liye)
            "sources": sources,
            "cached": False,
            "error": None,
        }
        _cache[cache_key] = result
        print("📦 Response ready")
        return result

    except Exception as e:
        return {
            "answer":  None,
            "sources": [],
            "cached":  False,
            "error":   str(e),
        }


def rebuild_index():
    """Force rebuild the vector index."""
    global _qa_chain, _cache
    import shutil
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
    _qa_chain = None
    _cache = {}
    build_vector_store(force_rebuild=True)
    return {"message": "Index rebuilt successfully!"}


def get_stats():
    """Get basic stats about the index."""
    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")] if os.path.exists(PDF_FOLDER) else []
    indexed = os.path.exists(CHROMA_DIR)
    vector_count = 0
    if indexed:
        try:
            embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
            vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
            vector_count = vs._collection.count()
        except:
            pass
    return {
        "pdf_count":    len(pdf_files),
        "pdf_files":    pdf_files,
        "is_indexed":   indexed,
        "vector_count": vector_count,
        "cached_queries": len(_cache),
    }