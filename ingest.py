from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import os

load_dotenv()

def ingest_all_cvs(cvs_folder="./csv"):
    all_chunks = []
    
    # Get all PDFs from the cvs folder
    pdf_files = [f for f in os.listdir(cvs_folder) if f.endswith(".pdf")]
    
    if not pdf_files:
        print("No PDFs found in cvs folder!")
        return
    
    print(f"Found {len(pdf_files)} CVs: {pdf_files}\n")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    
    for pdf_file in pdf_files:
        pdf_path = os.path.join(cvs_folder, pdf_file)
        print(f"Loading {pdf_file}...")
        
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        # TAG each document with the candidate filename — this is the key new concept
        for doc in documents:
            doc.metadata["candidate"] = pdf_file.replace(".pdf", "")
            doc.metadata["source"] = pdf_file
        
        chunks = splitter.split_documents(documents)
        all_chunks.extend(chunks)
        print(f"  {len(documents)} pages → {len(chunks)} chunks")
    
    print(f"\nTotal chunks across all CVs: {len(all_chunks)}")
    print("Embedding and storing in ChromaDB...")
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    vectorstore = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    print("Done! All CVs stored in ChromaDB.")
    print(f"Each chunk is tagged with candidate name for source tracking.")

if __name__ == "__main__":
    ingest_all_cvs()