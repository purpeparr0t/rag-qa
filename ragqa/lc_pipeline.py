"""LangChain orchestration of the RAG pipeline (proposal section 5.3; brief: "LangChain or Haystack").

A thin wrapper around the project's own code, used by the demo and the CLI (scripts/ask.py).
Evaluation code never imports this module, so no reported number depends on LangChain
(README rule; checked by tests/test_lc_pipeline.py).

Pieces:
- EncoderEmbeddings: the project's dense Encoder (MiniLM) as a LangChain `Embeddings`.
- faiss_vectorstore(dense): a LangChain FAISS vector store over the SAME faiss.IndexFlatIP
  and vectors as DenseRetriever (no re-encoding, no copy), cosine scores via inner product.
- VectorStoreScoredRetriever: LangChain retriever over that store that keeps the scores.
- ProjectRetriever: LangChain retriever that calls our BM25 or hybrid (RRF) code.
- build_rag_chain(retriever, generator): an LCEL chain
      {"question", "closed_book"?} -> retrieve -> build_context (word budget) -> answer
  returning the question, answer, retrieved passages (with scores), the passages that fit the
  context budget, and whether the context was truncated. The prompt is built inside the
  generator (Track G's answer(question, passages)), so the chain and the evaluation runs use
  exactly the same prompt. Flan-T5 is called directly, not via HuggingFacePipeline (D10).

Documents carry metadata {"passage_id", "score", "rank"}; doc_to_passage() converts back.
"""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from . import config
from .interface import Generator, Retriever, build_context
from .schema import Passage


# ------------------------------------------------------------------ conversions

def passage_to_doc(p: Passage, rank: int) -> Document:
    return Document(page_content=p["text"], id=p["passage_id"],
                    metadata={"passage_id": p["passage_id"], "score": float(p["score"]),
                              "rank": rank})


def doc_to_passage(d: Document) -> Passage:
    return Passage(passage_id=d.metadata["passage_id"], text=d.page_content,
                   score=float(d.metadata.get("score", 0.0)))


# ------------------------------------------------------------------ dense: FAISS vector store

class EncoderEmbeddings(Embeddings):
    """Wraps a project Encoder (L2-normalised vectors) as LangChain Embeddings."""

    def __init__(self, encoder):
        self.encoder = encoder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(list(texts)).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encoder.encode([text])[0].tolist()


def faiss_vectorstore(dense):
    """LangChain FAISS store sharing DenseRetriever's index (IndexFlatIP, normalised vectors)."""
    from langchain_community.docstore.in_memory import InMemoryDocstore
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy

    docstore = InMemoryDocstore({
        cid: Document(page_content=text, id=cid, metadata={"passage_id": cid})
        for cid, text in zip(dense.ids, dense.texts)
    })
    return FAISS(embedding_function=EncoderEmbeddings(dense.encoder), index=dense.index,
                 docstore=docstore, index_to_docstore_id=dict(enumerate(dense.ids)),
                 normalize_L2=False, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)


class VectorStoreScoredRetriever(BaseRetriever):
    """Top-k from a LangChain vector store, with the similarity score kept in metadata."""

    vectorstore: Any
    k: int = 10
    label: str = "dense"

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hits = self.vectorstore.similarity_search_with_score(query, k=self.k)
        return [Document(page_content=d.page_content, id=d.metadata["passage_id"],
                         metadata={**d.metadata, "score": float(s), "rank": r})
                for r, (d, s) in enumerate(hits, start=1)]


# ------------------------------------------------------------------ BM25 / hybrid: our code

class ProjectRetriever(BaseRetriever):
    """Any project Retriever (BM25, hybrid RRF, ...) as a LangChain retriever."""

    retriever: Any
    k: int = 10

    @property
    def label(self) -> str:
        return self.retriever.name

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [passage_to_doc(p, r)
                for r, p in enumerate(self.retriever.retrieve(query, self.k), start=1)]


def langchain_retriever(retriever: Retriever, k: int = 10) -> BaseRetriever:
    """Dense -> FAISS vector store retriever; anything else -> ProjectRetriever."""
    from .retrievers.dense import DenseRetriever

    if isinstance(retriever, DenseRetriever):
        return VectorStoreScoredRetriever(vectorstore=faiss_vectorstore(retriever), k=k,
                                          label=retriever.name)
    return ProjectRetriever(retriever=retriever, k=k)


# ------------------------------------------------------------------ the chain

def build_rag_chain(retriever: BaseRetriever, generator: Generator,
                    budget_words: int = config.CONTEXT_BUDGET_WORDS,
                    prompt_id: str | None = None) -> Runnable:
    """LCEL chain. Input: {"question": str, "closed_book": bool (optional)} or a plain str.

    Output: {"question", "closed_book", "retrieved": list[Passage], "context": list[Passage],
             "truncated": bool, "answer": str}. Closed-book skips retrieval and calls
    answer(question, []), as in the interface. prompt_id is passed to generators that offer
    generate_interactive (the demo's Flan-T5 adapter); None keeps the generator's default.
    """

    def normalise(inp) -> dict:
        if isinstance(inp, str):
            return {"question": inp, "closed_book": False}
        return {"question": inp["question"], "closed_book": bool(inp.get("closed_book", False))}

    def retrieve(x: dict) -> list[Passage]:
        if x["closed_book"]:
            return []
        return [doc_to_passage(d) for d in retriever.invoke(x["question"])]

    def generate(x: dict) -> dict:
        interactive = getattr(
            generator, "generate_interactive", None
        )

        if callable(interactive):
            extra = {} if prompt_id is None else {"prompt_id": prompt_id}
            result = interactive(
                x["question"],
                x["retrieved"],
                closed_book=x["closed_book"],
                budget_words=budget_words,
                **extra,
            )

            return {
                **x,
                "context": result["context"],
                "truncated": result["truncated"],
                "answer": result["answer"],
                "generation_info": result["generation_info"],
            }

        ctx, truncated = build_context(
            x["retrieved"], budget_words
        )

        return {
            **x,
            "context": ctx,
            "truncated": truncated,
            "answer": generator.answer(x["question"], ctx),
        }

    return (
        RunnableLambda(normalise, name="input")
        | RunnablePassthrough.assign(retrieved=RunnableLambda(retrieve, name="retrieve"))
        | RunnableLambda(generate, name="generate")
    ).with_config(run_name="rag_qa")
