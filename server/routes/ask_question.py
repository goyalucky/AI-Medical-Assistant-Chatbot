from fastapi import APIRouter, Form
from fastapi.responses import JSONResponse
from modules.llm import get_llm_chain
from modules.query_handlers import query_chain
from langchain_core.documents import Document
from langchain.schema import BaseRetriever
from langchain_community.embeddings import HuggingFaceEmbeddings
from pinecone import Pinecone
from pydantic import Field
from typing import List
from logger import logger
import os

router = APIRouter()

@router.post("/ask/")
async def ask_question(question: str = Form(...)):
    try:
        logger.info(f"User query: {question}")
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

        # ✅ HuggingFace embeddings
        embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        embedded_query = embed_model.embed_query(question)

        res = index.query(vector=embedded_query, top_k=3, include_metadata=True)

        # ✅ Ensure text is always string
        docs = [
            Document(
                page_content=str(match["metadata"].get("text", "")) or "",
                metadata={k: ("" if v is None else v) for k, v in match["metadata"].items()}
            )
            for match in res.get("matches", [])
        ]

        # ✅ Correct retriever class
        class SimpleRetriever(BaseRetriever):
            docs: List[Document] = Field(default_factory=list)

            def _get_relevant_documents(self, query: str) -> List[Document]:
                return self.docs

        retriever = SimpleRetriever(docs=docs)  # ✅ instantiate properly
        chain = get_llm_chain(retriever)
        result = query_chain(chain, question)

        logger.info("Question processed successfully")
        return result

    except Exception as e:
        logger.exception("Error processing question")
        return JSONResponse(status_code=500, content={"error": str(e)})
