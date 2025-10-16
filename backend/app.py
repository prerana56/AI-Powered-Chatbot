'''from fastapi import FastAPI
from pydantic import BaseModel
from vector_store import create_vector_store
#from langchain_openai import ChatOpenAI
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os

load_dotenv()

app = FastAPI()
vectorstore = create_vector_store()
llm = ChatOpenAI(temperature=0)
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

class Query(BaseModel):
    question: str

@app.post("/query")
def query_bot(query: Query):
    result = f"You asked: {query.question}"

    return {"answer": result}
import uvicorn

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)'''

from fastapi import FastAPI
from pydantic import BaseModel
from vector_store import create_vector_store
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os
from fastapi.middleware.cors import CORSMiddleware


load_dotenv()

# Initialize FastAPI
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # allow React app
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load vector store
vectorstore = create_vector_store()

# Load HuggingFace model
model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_length=256)

# Wrap with LangChain
llm = HuggingFacePipeline(pipeline=pipe)

# Create RetrievalQA chain
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

# Define request model
class Query(BaseModel):
    question: str

# Define endpoint
@app.post("/query")
def query_bot(query: Query):
    try:
        result = qa_chain.run(query.question)
        return {"answer": result}
    except Exception as e:
        return {"error": str(e)}

# For running directly
import uvicorn
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
