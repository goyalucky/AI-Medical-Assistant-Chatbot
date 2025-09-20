from fastapi import APIRouter, UploadFile, File
from typing import List
from modules.load_vectorstore import load_vectorstore
from fastapi.responses import JSONResponse
from logger import logger
import asyncio

router = APIRouter()

@router.post("/upload_pdfs/")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    try:
        logger.info("Received uploaded files")

        # Run the blocking load_vectorstore in a thread pool
        await asyncio.to_thread(load_vectorstore, files)

        logger.info("PDFs added to vector store")
        return {"message": "Files processed and vectorstore updated"}
    except Exception as e:
        logger.exception("Error uploading PDFs")
        return JSONResponse(status_code=500, content={"error": str(e)})
