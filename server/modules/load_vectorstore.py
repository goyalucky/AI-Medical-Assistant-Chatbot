import os
import time
from pathlib import Path
from dotenv import load_dotenv
from tqdm.auto import tqdm
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = "us-east-1"
PINECONE_INDEX_NAME = "medicalindex"

UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)
spec = ServerlessSpec(cloud="aws", region=PINECONE_ENV)

# ✅ Always HuggingFace 384-dim embeddings
def get_embeddings_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"), 384

# Load, split, embed and upsert pdf docs content
def load_vectorstore(uploaded_files):
    embed_model, embedding_dim = get_embeddings_model()

    # Ensure Pinecone index has correct dimension
    existing_indexes = [i["name"] for i in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing_indexes:
        print(f"📌 Creating new index {PINECONE_INDEX_NAME} with dim {embedding_dim}")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=embedding_dim,
            metric="dotproduct",
            spec=spec,
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(5)
    else:
        # Check if dimension matches, else recreate
        index_info = pc.describe_index(PINECONE_INDEX_NAME)
        if index_info.dimension != embedding_dim:
            print(f"⚠️ Dimension mismatch! Recreating index {PINECONE_INDEX_NAME}...")
            pc.delete_index(PINECONE_INDEX_NAME)
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=embedding_dim,
                metric="dotproduct",
                spec=spec,
            )
            while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
                time.sleep(5)

    index = pc.Index(PINECONE_INDEX_NAME)

    file_paths = []
    for file in uploaded_files:
        save_path = Path(UPLOAD_DIR) / file.filename
        with open(save_path, "wb") as f:
            f.write(file.file.read())
        file_paths.append(str(save_path))

    for file_path in file_paths:
        loader = PyMuPDFLoader(file_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        chunks = splitter.split_documents(documents)

        texts = [chunk.page_content for chunk in chunks]
        metadata = [chunk.metadata for chunk in chunks]
        ids = [f"{Path(file_path).stem}-{i}" for i in range(len(chunks))]

        print(f"🔹 Embedding chunks for {file_path}...")
        embeddings = embed_model.embed_documents(texts)

        print("📤 Upserting embeddings into Pinecone...")
        with tqdm(total=len(embeddings), desc="Upserting to Pinecone") as progress:
            index.upsert(vectors=zip(ids, embeddings, metadata))
            progress.update(len(embeddings))

        print(f"✅ Upload complete for {file_path}")
