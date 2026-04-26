from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
import os

# --- YOUR CONFIGURATION ---
# Use your current Gemini API Key here
api_key = "AIzaSyAzHQNW4XmX1XWUoc1ZXUNxVmC1dZWqZNE"

# 1. Initialize the LLM (The Processor)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=0.1)

# 2. Initialize LOCAL Embeddings (The fail-safe way to avoid 404 errors)
# This model downloads once (~80MB) and runs on your CPU.
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def create_vector_db():
    # Load data from the CSV
    loader = CSVLoader(file_path='codebasics_faqs.csv', source_column="prompt")
    data = loader.load()
    
    # Create a FAISS database using the local embeddings
    vectordb = FAISS.from_documents(data, embeddings)
    
    # Save the database locally to a folder
    vectordb.save_local("faiss_index")

def get_qa_chain():
    # Load the local database
    vectordb = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    
    # Create a retriever
    retriever = vectordb.as_retriever()
    
    # Build the Q&A Chain
    chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)
    return chain