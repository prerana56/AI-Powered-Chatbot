from langchain_community.document_loaders import TextLoader, UnstructuredMarkdownLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_all_documents():
    docs = []
    loaders = [
        TextLoader("../data/admission_faq.txt"),
        UnstructuredMarkdownLoader("../data/courses_offered.md"),
        TextLoader("../data/scholarship_policy.txt"),
    ]
    for loader in loaders:
        docs.extend(loader.load())
    return docs

def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)
