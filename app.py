import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from groq import Groq
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(page_title="AI HR Assistant", page_icon="🧑‍💼", layout="wide")
st.title("🧑‍💼 AI HR Assistant")
st.caption("Upload CVs and find the best candidate for any role using AI")

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def load_existing_vectorstore():
    if os.path.exists("./chroma_db"):
        embeddings = get_embeddings()
        return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    return None

def ingest_uploaded_cvs(uploaded_files):
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    embeddings = get_embeddings()

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
            f.write(uploaded_file.read())
            tmp_path = f.name

        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        candidate_name = uploaded_file.name.replace(".pdf", "")

        for doc in documents:
            doc.metadata["candidate"] = candidate_name
            doc.metadata["source"] = uploaded_file.name

        chunks = splitter.split_documents(documents)
        all_chunks.extend(chunks)

    vectorstore = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    return vectorstore

def rank_candidates(vectorstore, role_query, chat_history):
    # Retrieve top chunks across ALL CVs
    retriever = vectorstore.as_retriever(search_kwargs={"k": 12})
    docs = retriever.invoke(role_query)

    # Group chunks by candidate
    candidates = {}
    for doc in docs:
        name = doc.metadata.get("candidate", "Unknown")
        if name not in candidates:
            candidates[name] = []
        candidates[name].append(doc.page_content)

    # Build context per candidate
    context = ""
    for name, chunks in candidates.items():
        context += f"\n\n=== CANDIDATE: {name} ===\n"
        context += "\n".join(chunks)

    # Build conversation history
    history_text = ""
    for msg in chat_history:
        history_text += f"{msg['role'].upper()}: {msg['content']}\n"

    prompt = f"""You are an expert HR recruiter and talent acquisition specialist.

Analyze the candidate profiles below and answer the query.
Always mention candidate names explicitly in your response.
Rank candidates when asked, with clear reasons for each ranking.
If asked a follow-up question, refer to the previous conversation.

Candidate Profiles:
{context}

Previous Conversation:
{history_text}

HR Query: {role_query}

Provide a structured response with:
1. Direct answer to the query
2. Candidate rankings (if applicable) with name, strengths, and gaps
3. Your recommendation
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are an expert HR recruiter. Always base your answers strictly on the candidate profiles provided."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=2000
    )
    return response.choices[0].message.content, docs

# --- SIDEBAR ---
with st.sidebar:
    st.header("📁 Upload CVs")
    uploaded_files = st.file_uploader(
        "Upload candidate CVs (PDF)",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("🔄 Ingest CVs", type="primary", use_container_width=True):
            with st.spinner("Reading and indexing all CVs..."):
                st.session_state.vectorstore = ingest_uploaded_cvs(uploaded_files)
            st.success(f"✅ {len(uploaded_files)} CVs indexed!")

    st.divider()

    # Load from existing chroma_db
    if st.button("📂 Load Previously Indexed CVs", use_container_width=True):
        vs = load_existing_vectorstore()
        if vs:
            st.session_state.vectorstore = vs
            st.success("✅ Loaded existing CV database!")
        else:
            st.error("No existing database found.")

    st.divider()
    st.caption("💡 Tips for good queries:")
    st.caption("• Who is best for a Python developer role?")
    st.caption("• Which candidate has banking experience?")
    st.caption("• Compare candidate 1 and candidate 2")
    st.caption("• Who has the most leadership experience?")

# --- MAIN CHAT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if query := st.chat_input("Ask about candidates... e.g. 'Who is best for a Python developer role?'"):
    if "vectorstore" not in st.session_state:
        st.warning("⚠️ Please upload CVs or load existing database first!")
    else:
        # Show user message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing candidates..."):
                answer, docs = rank_candidates(
                    st.session_state.vectorstore,
                    query,
                    st.session_state.messages
                )
            st.markdown(answer)

            # Show which candidates were retrieved
            with st.expander("📋 Candidate chunks retrieved"):
                seen = set()
                for doc in docs:
                    name = doc.metadata.get("candidate", "Unknown")
                    if name not in seen:
                        seen.add(name)
                        st.markdown(f"**{name}** (page {doc.metadata.get('page', '?')})")
                        st.caption(doc.page_content[:200])

        st.session_state.messages.append({"role": "assistant", "content": answer})