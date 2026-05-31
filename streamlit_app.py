import os
import time
import streamlit as st

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

from prompt_template import prompt_template

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Cortex // Personal Knowledge Base",
    page_icon="🧠",
    layout="wide"
)

# =========================================================
# CONFIGURATION CONSTANTS
# =========================================================
DB_DIR = "chroma_db"
DOCS_DIR = "docs"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

TOP_K = 5
FETCH_K = 10

SIMILARITY_THRESHOLD = 0.9

# =========================================================
# AZURE AI STUDIO SIDEBAR: CONFIGURATION PANELS
# =========================================================
with st.sidebar:
    st.title("⚙️ Context & Session")
    
    tab_deploy, tab_params = st.tabs(["Deployments", "Parameters"])
    
    with tab_deploy:
        st.markdown("### LLM Selection")
        st.info("**Model Name:** `llama3` \n\n**Provider:** Local (Ollama)")
        
        st.markdown("### Vector Settings")
        st.info("**Embedder:** `nomic-embed-text` \n\n**Metric:** Cosine")
        
    with tab_params:
        st.markdown("### Chunking Properties")
        st.metric(label="Chunk Size", value=CHUNK_SIZE)
        st.metric(label="Chunk Overlap", value=CHUNK_OVERLAP)
        
        st.markdown("### Retrieval Properties")
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Top K", value=TOP_K)
        with col2:
            st.metric(label="Fetch K", value=FETCH_K)
            
        st.slider("Similarity Threshold", 0.0, 1.0, SIMILARITY_THRESHOLD, disabled=True)

# =========================================================
# INITIALIZE PIPELINE (UI-FREE FOR CACHING COMPLIANCE)
# =========================================================
@st.cache_resource
def get_embeddings_and_llm():
    """Cache the heavy LLM and Embedding instances safely."""
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    llm = ChatOllama(model="llama3", temperature=0.0)
    return embeddings, llm

def build_or_load_vectorstore(embeddings):
    """Handles Vector DB creation. Spinner/Toasts live here safely."""
    collection_metadata = {"hnsw:space": "cosine"}

    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        return Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings,
            collection_metadata=collection_metadata
        )
    else:
        # Streamlit UI elements are perfectly safe here since this wrapper isn't cached
        with st.spinner("📦 Indexing workspace documents into vector database..."):
            pdf_files = [
                os.path.join(DOCS_DIR, file)
                for file in os.listdir(DOCS_DIR)
                if file.endswith(".pdf")
            ]

            all_documents = []
            for pdf in pdf_files:
                loader = PyMuPDFLoader(pdf)
                documents = loader.load()
                for doc in documents:
                    doc.metadata["source"] = os.path.basename(pdf)
                all_documents.extend(documents)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP
            )
            docs = splitter.split_documents(all_documents)

            vectorstore = Chroma.from_documents(
                documents=docs,
                embedding=embeddings,
                persist_directory=DB_DIR,
                collection_metadata=collection_metadata
            )
            st.toast("Database initialization successful!", icon="✅")
            return vectorstore

# Safe execution workflow
embeddings, llm = get_embeddings_and_llm()
vectorstore = build_or_load_vectorstore(embeddings)

# =========================================================
# SESSION STATE
# =========================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "retrieved_docs" not in st.session_state:
    st.session_state.retrieved_docs = []

# =========================================================
# MAIN LAYOUT - CHAT PLAYGROUND & TRACE / DATA RECOVERY VIEW
# =========================================================
chat_col, source_col = st.columns([1.8, 1.2], gap="large")

with chat_col:
    st.subheader("🤖 My Personal ChatGpt")
    st.caption("Interact with your indexed personal workspace. Security context and prompt flows are localized.")
    st.divider()

    # Chat History
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User Input Field
    user_query = st.chat_input("Ask questions about your documents...")

    # Process Query Pipeline
    if user_query:
        with st.chat_message("user"):
            st.markdown(user_query)

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query
        })

        with st.chat_message("assistant"):
            response_placeholder = st.empty()

            try:
                start_time = time.time()

                # Search Collection
                docs_and_scores = vectorstore.similarity_search_with_score(
                    user_query,
                    k=FETCH_K
                )

                unique_docs = []
                seen_content = set()

                for doc, score in docs_and_scores:
                    if score > SIMILARITY_THRESHOLD:
                        continue

                    if doc.page_content not in seen_content:
                        doc.metadata["score"] = float(score)
                        unique_docs.append(doc)
                        seen_content.add(doc.page_content)

                unique_docs = unique_docs[:TOP_K]
                st.session_state.retrieved_docs = unique_docs

                # No Relevant Grounding Data Found
                if not unique_docs:
                    final_response = "The requested information could not be found within the context files uploaded to the local database workspace."
                    response_placeholder.markdown(final_response)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": final_response
                    })
                else:
                    context = "\n\n".join([doc.page_content for doc in unique_docs])
                    messages = prompt_template.format_messages(
                        context=context,
                        question=user_query
                    )

                    full_response = ""
                    for chunk in llm.stream(messages):
                        if chunk.content:
                            full_response += chunk.content
                            response_placeholder.markdown(full_response + "▌")

                    response_placeholder.markdown(full_response)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": full_response
                    })

                total_time = round(time.time() - start_time, 2)
                st.caption(f"⏱️ Latency: {total_time}s | Status: Ready")

            except Exception as e:
                st.error(f"❌ Inference Pipeline Fault: {e}")

# =========================================================
# RIGHT PANEL: AUDIT & RETRIEVED GROUNDING DATA
# =========================================================
with source_col:
    st.subheader("🔍 Vector Index Trace")
    st.caption("Real-time content chunks fetched to ground the LLM's response flow.")
    st.divider()

    if st.session_state.retrieved_docs:
        for index, doc in enumerate(st.session_state.retrieved_docs):
            source = doc.metadata.get("source", "Unknown Asset")
            page = doc.metadata.get("page", 0)
            score = round(doc.metadata.get("score", 0), 4)

            with st.container(border=True):
                st.markdown(f"##### **Chunk {index + 1}:** `{source}`")
                
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.caption(f"📄 **Page:** {page + 1}")
                with col_m2:
                    st.caption(f"🎯 **Cosine Distance:** `{score}`")
                
                st.markdown("---")
                st.markdown(doc.page_content)
    else:
        st.info("No query processed yet. Grounding vector assets will populate here once evaluation begins.")