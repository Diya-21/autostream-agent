"""
rag_pipeline.py — RAG (Retrieval-Augmented Generation) Pipeline.

This module:
1. Loads the knowledge base from JSON
2. Chunks it into semantically meaningful segments
3. Embeds chunks using sentence-transformers (runs locally — no API cost)
4. Stores them in a FAISS vector index
5. Retrieves the top-K most relevant chunks for any user query

NO answers are hardcoded — every response is grounded in retrieved context.
"""

import json
import logging
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from .config import (
    KNOWLEDGE_BASE_PATH,
    VECTORSTORE_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RESULTS,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# KNOWLEDGE BASE LOADER
# ══════════════════════════════════════════════════════════════════════════════

def _load_knowledge_base() -> List[Document]:
    """
    Parse the JSON knowledge base into LangChain Document objects.
    Each logical section becomes a separate document with metadata.
    """
    with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as f:
        kb = json.load(f)

    documents: List[Document] = []

    # ── Company Info ──────────────────────────────────────────────────────
    company = kb.get("company", {})
    if company:
        doc_text = (
            f"Company: {company.get('name', '')}\n"
            f"Tagline: {company.get('tagline', '')}\n"
            f"Description: {company.get('description', '')}"
        )
        documents.append(Document(page_content=doc_text, metadata={"source": "company_info"}))

    # ── Plans / Pricing ───────────────────────────────────────────────────
    for plan in kb.get("plans", []):
        features_str = "\n".join(f"  - {f}" for f in plan.get("features", []))
        doc_text = (
            f"Plan: {plan['name']}\n"
            f"Price: {plan['price']}\n"
            f"Features:\n{features_str}\n"
            f"Best For: {plan.get('best_for', 'N/A')}"
        )
        documents.append(Document(
            page_content=doc_text,
            metadata={"source": "pricing", "plan": plan["name"]}
        ))

    # ── Policies ──────────────────────────────────────────────────────────
    for policy in kb.get("policies", []):
        doc_text = f"Policy — {policy['topic']}:\n{policy['details']}"
        documents.append(Document(
            page_content=doc_text,
            metadata={"source": "policy", "topic": policy["topic"]}
        ))

    # ── FAQ ────────────────────────────────────────────────────────────────
    for faq in kb.get("faq", []):
        doc_text = f"Q: {faq['question']}\nA: {faq['answer']}"
        documents.append(Document(
            page_content=doc_text,
            metadata={"source": "faq"}
        ))

    logger.info(f"📚 Loaded {len(documents)} documents from knowledge base")
    return documents


# ══════════════════════════════════════════════════════════════════════════════
# EMBEDDINGS FACTORY
# ══════════════════════════════════════════════════════════════════════════════

def _get_embeddings() -> HuggingFaceEmbeddings:
    """
    Create the embedding model using sentence-transformers.
    Runs 100% locally — no API calls, no token cost.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ══════════════════════════════════════════════════════════════════════════════
# VECTOR STORE BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def _build_vectorstore(documents: List[Document]) -> FAISS:
    """
    Split documents into chunks, embed them, and create a FAISS index.
    """
    # Split into smaller chunks for better retrieval precision
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"🔪 Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    # Embed and index using local sentence-transformers
    embeddings = _get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Persist locally so we don't re-embed on every run
    Path(VECTORSTORE_DIR).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    logger.info(f"💾 Vector store saved to {VECTORSTORE_DIR}")

    return vectorstore


# ══════════════════════════════════════════════════════════════════════════════
# RAG PIPELINE CLASS
# ══════════════════════════════════════════════════════════════════════════════

class RAGPipeline:
    """
    Encapsulates the entire RAG pipeline: load → chunk → embed → retrieve.
    
    Embedding runs locally using sentence-transformers.
    FAISS index is persisted to disk for fast restarts.
    """

    def __init__(self):
        self.vectorstore = None
        self.retriever = None
        self._initialize()

    def _initialize(self):
        """Load or build the vector store."""
        embeddings = _get_embeddings()

        # Try to load an existing index first
        index_path = Path(VECTORSTORE_DIR)
        if index_path.exists() and (index_path / "index.faiss").exists():
            logger.info("📂 Loading existing FAISS index...")
            self.vectorstore = FAISS.load_local(
                str(VECTORSTORE_DIR), embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            logger.info("🏗️  Building new FAISS index from knowledge base...")
            documents = _load_knowledge_base()
            self.vectorstore = _build_vectorstore(documents)

        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": TOP_K_RESULTS},
        )
        logger.info(f"✅ RAG Pipeline ready (top_k={TOP_K_RESULTS})")

    def retrieve(self, query: str) -> str:
        """
        Retrieve the most relevant knowledge base chunks for a given query.
        
        Returns a formatted string of the retrieved context.
        """
        docs = self.retriever.invoke(query)

        if not docs:
            logger.warning(f"⚠️  No documents retrieved for query: '{query}'")
            return "No relevant information found in the knowledge base."

        # Format retrieved chunks with source metadata
        context_parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            context_parts.append(f"[Source: {source}]\n{doc.page_content}")
            logger.debug(f"  📄 Chunk {i} ({source}): {doc.page_content[:80]}...")

        context = "\n\n---\n\n".join(context_parts)
        logger.info(f"🔍 Retrieved {len(docs)} chunks for: '{query[:50]}...'")
        return context

    def rebuild_index(self):
        """Force rebuild the vector store from the knowledge base."""
        logger.info("🔄 Rebuilding FAISS index...")
        documents = _load_knowledge_base()
        self.vectorstore = _build_vectorstore(documents)
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": TOP_K_RESULTS},
        )
        logger.info("✅ Index rebuilt")
