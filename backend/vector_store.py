# vector_store.py
from langchain_community.vectorstores import Chroma
#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings




from document_loader import load_all_documents, chunk_documents

def create_vector_store():
    documents = load_all_documents()
    chunks = chunk_documents(documents)
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


    vectorstore = Chroma.from_documents(
        chunks,
        embedding,
        persist_directory="db"  # <-- Ensures storage on disk
    )
    #vectorstore.persist()  # <-- Saves the DB to disk
    return vectorstore

