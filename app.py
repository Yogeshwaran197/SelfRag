import os
import uuid
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from typing import TypedDict, List
from dotenv import load_dotenv
import sqlite3

load_dotenv()

# --------------- Custom CSS ---------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* Global */
.stApp {
    font-family: 'Inter', sans-serif;
    background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0f0f23 100%);
}

/* Hide default Streamlit branding */
#MainMenu, footer, header {visibility: hidden;}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid #21262d;
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #58a6ff !important;
}

/* Chat input */
.stChatInput {
    border: 1px solid #30363d !important;
    border-radius: 12px !important;
    background: #161b22 !important;
}
.stChatInput textarea {
    color: #e6edf3 !important;
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    border: 1px solid #21262d;
}
div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(135deg, #1a2332 0%, #1e2d3d 100%);
    border-color: #1f6feb33;
}
div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-assistant"]) {
    background: linear-gradient(135deg, #161b22 0%, #1c2333 100%);
    border-color: #3fb95033;
}

/* Status widget */
div[data-testid="stStatusWidget"] {
    border-radius: 10px !important;
    border: 1px solid #21262d !important;
    background: #0d1117 !important;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    border: 1px solid #238636;
    background: linear-gradient(135deg, #238636 0%, #2ea043 100%);
    color: white;
    font-weight: 600;
    padding: 8px 24px;
    transition: all 0.3s ease;
}
.stButton > button:hover {
    border-color: #3fb950;
    box-shadow: 0 0 20px rgba(46, 160, 67, 0.3);
    transform: translateY(-1px);
}

/* Inputs */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    border-radius: 10px;
    border: 1px solid #30363d;
    background: #0d1117;
    color: #e6edf3;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #58a6ff;
    box-shadow: 0 0 0 1px #58a6ff;
}

/* Radio buttons */
.stRadio > div {
    gap: 8px;
}
.stRadio > div > label {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 8px 16px;
    transition: all 0.2s;
}
.stRadio > div > label:hover {
    border-color: #58a6ff;
}

/* File uploader */
.stFileUploader {
    border-radius: 10px;
}
div[data-testid="stFileUploader"] {
    border: 2px dashed #30363d;
    border-radius: 12px;
    padding: 20px;
    background: #0d1117;
}
div[data-testid="stFileUploader"]:hover {
    border-color: #58a6ff;
    background: #111820;
}

/* Success / Info / Warning boxes */
div[data-testid="stAlert"] {
    border-radius: 10px;
    border-left-width: 4px;
}
div[data-testid="stAlert"][data-type="success"] {
    background: #0d2818;
    border-color: #238636;
}
div[data-testid="stAlert"][data-type="info"] {
    background: #0d1b2a;
    border-color: #1f6feb;
}
div[data-testid="stAlert"][data-type="warning"] {
    background: #2d1b00;
    border-color: #d29922;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}
::-webkit-scrollbar-track {
    background: #0d1117;
}
::-webkit-scrollbar-thumb {
    background: #30363d;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #484f58;
}

/* Header area */
.hero-container {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
    border: 1px solid #21262d;
    border-radius: 16px;
    padding: 32px;
    margin-bottom: 24px;
    text-align: center;
}
.hero-title {
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #58a6ff 0%, #bc8cff 50%, #f778ba 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}
.hero-subtitle {
    color: #8b949e;
    font-size: 1.1rem;
    margin: 0;
}

/* Capability cards */
.capability-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    transition: all 0.3s ease;
}
.capability-card:hover {
    border-color: #58a6ff;
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(88, 166, 255, 0.1);
}
.capability-icon {
    font-size: 2rem;
    margin-bottom: 8px;
}
.capability-title {
    color: #e6edf3;
    font-weight: 600;
    margin-bottom: 4px;
}
.capability-desc {
    color: #8b949e;
    font-size: 0.85rem;
}

/* Process steps */
.process-step {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 0;
}
.step-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
}
.step-active {
    background: #58a6ff;
    box-shadow: 0 0 8px #58a6ff80;
    animation: pulse 1.5s infinite;
}
.step-done {
    background: #3fb950;
}
.step-pending {
    background: #30363d;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

/* Divider */
.section-divider {
    border: none;
    border-top: 1px solid #21262d;
    margin: 20px 0;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="BAAI/bge-m3")


@st.cache_resource
def load_llm():
    return ChatGroq(model="openai/gpt-oss-120b")


def pdfloader(pdf_path):
    loader = PyPDFLoader(pdf_path)
    doc = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_documents(doc)


def web_loader(url):
    loader = WebBaseLoader([url])
    doc = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_documents(doc)


class AgentState(TypedDict):
    question: str
    generation: str
    document: List[str]
    filter_documents: List
    unfilter_documents: List
    retry_count: int


def build_graph(llm):
    embeddings = load_embeddings()

    def retriever_node(state: AgentState) -> AgentState:
        question = state["question"]
        retriever = st.session_state.retriever
        docs = retriever.invoke(question)
        if not docs:
            return {"document": ["not relevant document"]}
        result = [f"Document: {d.page_content}" for d in docs]
        return {"document": ["\n\n".join(result)]}

    def grader_node(state: AgentState) -> AgentState:
        system = """You are a grader assessing relevance of a retrieved document to a user question.
                    It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
                    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.
                    Reply with ONLY the word 'yes' or 'no'. Nothing else."""
        prompt_grader = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
        ])
        chain = prompt_grader | llm | StrOutputParser()

        document = state["document"]
        question = state["question"]
        filter_documents = []
        unfilter_documents = []

        for doc in document:
            response = chain.invoke({"document": doc, "question": question})
            score = response.strip().lower()
            if "yes" in score:
                filter_documents.append(doc)
            else:
                unfilter_documents.append(doc)

        return {"filter_documents": filter_documents, "unfilter_documents": unfilter_documents, "question": question}

    def decide_to_generate(state: AgentState) -> str:
        return "generate" if state["filter_documents"] else "transform_query"

    def generate(state: AgentState) -> AgentState:
        prompt = ChatPromptTemplate.from_template(
            """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
                Question: {question}
                Context: {context}
                Answer:"""
        )
        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({"question": state["question"], "context": state["filter_documents"]})
        return {"generation": response}

    def should_contiue_generation(state: AgentState) -> str:
        retry_count = state.get("retry_count", 0)
        if retry_count >= 3:
            return "userful"
        system = """You are a grader assessing whether an answer addresses / resolves a question.
            Reply with ONLY the word 'yes' or 'no'. 'Yes' means that the answer resolves the question."""
        answer_prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
        ])
        chain = answer_prompt | llm | StrOutputParser()
        response = chain.invoke({"question": state["question"], "generation": state["generation"]})
        return "userful" if "yes" in response.strip().lower() else "not_useful"

    def trandform_query(state: AgentState) -> AgentState:
        question = state["question"]
        document = state["document"]
        retry_count = state.get("retry_count", 0) + 1
        system = """You are a question re-writer that converts an input question into a better optimized version for vector store retrieval document.
        You are given both a question and a document.
        - First, check if the question is relevant to the document by identifying a connection or relevance between them.
        - If there is a little relevancy, rewrite the question based on the semantic intent of the question and the context of the document.
        - If no relevance is found, simply return this single word "question not relevant." dont return the entire phrase
        Your goal is to ensure the rewritten question aligns well with the document for better retrieval."""
        re_write_prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", """Here is the initial question: \n\n {question} \n,
                    Here is the document: \n\n {documents} \n ,
                    Formulate an improved question. if possible other return 'question not relevant'."""),
        ])
        chain = re_write_prompt | llm | StrOutputParser()
        response = chain.invoke({"question": question, "documents": document})

        if response.strip().lower() == "question not relevant":
            return {"document": document, "question": response, "generation": "Document not at all revelant", "retry_count": retry_count}
        return {"document": document, "question": response, "retry_count": retry_count}

    def should_contiue_tranform(state: AgentState) -> str:
        retry_count = state.get("retry_count", 0)
        if retry_count >= 3:
            return "query_not_at_all_relevant"
        if state["question"].strip().lower() == "question not relevant":
            return "query_not_at_all_relevant"
        return "retriever"

    graph = StateGraph(AgentState)
    graph.add_node("retriever", retriever_node)
    graph.add_node("grader", grader_node)
    graph.add_node("generator", generate)
    graph.add_node("transformer", trandform_query)

    graph.add_edge(START, "retriever")
    graph.add_edge("retriever", "grader")

    graph.add_conditional_edges("grader", decide_to_generate, {
        "transform_query": "transformer",
        "generate": "generator",
    })
    graph.add_conditional_edges("generator", should_contiue_generation, {
        "userful": END,
        "not_useful": "transformer",
    })
    graph.add_conditional_edges("transformer", should_contiue_tranform, {
        "retriever": "retriever",
        "query_not_at_all_relevant": END,
    })

    conn = sqlite3.connect("selfrag.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return graph.compile(checkpointer=checkpointer)


# --------------- Streamlit UI ---------------

st.set_page_config(page_title="SelfRAG", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

if "ingested" not in st.session_state:
    st.session_state.ingested = False
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Hero Section ---
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🧠 SelfRAG</div>
    <p class="hero-subtitle">Self-Reflective Retrieval-Augmented Generation</p>
</div>
""", unsafe_allow_html=True)

# --- Capability Cards ---
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    <div class="capability-card">
        <div class="capability-icon">📄</div>
        <div class="capability-title">Ingest</div>
        <div class="capability-desc">Upload PDFs or paste URLs to build your knowledge base</div>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown("""
    <div class="capability-card">
        <div class="capability-icon">🔍</div>
        <div class="capability-title">Retrieve</div>
        <div class="capability-desc">Smart chunking with MMR search for relevant context</div>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown("""
    <div class="capability-card">
        <div class="capability-icon">🤔</div>
        <div class="capability-title">Reflect</div>
        <div class="capability-desc">Self-grading & query transformation for better answers</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# --- Sidebar: Document Ingestion ---
with st.sidebar:
    st.markdown("### 📁 Document Source")
    ingest_method = st.radio("Choose method:", ["📄 Upload PDF", "🔗 Paste URL"], label_visibility="collapsed")

    if ingest_method == "📄 Upload PDF":
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded_file and st.button("⚡ Ingest PDF", use_container_width=True):
            with st.spinner("Loading embedding model..."):
                embeddings = load_embeddings()
            with st.spinner("Processing PDF..."):
                temp_path = os.path.join(os.getcwd(), uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                try:
                    chunks = pdfloader(temp_path)
                    persist_directory = os.path.join(os.getcwd(), "SelfRag")
                    vectorstore = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings,
                        persist_directory=persist_directory,
                        collection_name="SelfRag",
                    )
                    st.session_state.retriever = vectorstore.as_retriever(
                        search_type="mmr",
                        search_kwargs={"k": 5, "fetch_k": 15, "lambda_mult": 0.5},
                    )
                    llm = load_llm()
                    st.session_state.graph = build_graph(llm)
                    st.session_state.thread_id = str(uuid.uuid4())
                    st.session_state.ingested = True
                    st.success(f"✅ Ingested {len(chunks)} chunks")
                except Exception as e:
                    st.error(f"Error: {e}")
                finally:
                    os.remove(temp_path)

    else:
        url = st.text_input("Enter URL:", placeholder="https://example.com/article", label_visibility="collapsed")
        if url and st.button("⚡ Ingest URL", use_container_width=True):
            with st.spinner("Loading embedding model..."):
                embeddings = load_embeddings()
            with st.spinner("Processing URL..."):
                try:
                    chunks = web_loader(url)
                    persist_directory = os.path.join(os.getcwd(), "SelfRag")
                    vectorstore = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings,
                        persist_directory=persist_directory,
                        collection_name="SelfRag",
                    )
                    st.session_state.retriever = vectorstore.as_retriever(
                        search_type="mmr",
                        search_kwargs={"k": 5, "fetch_k": 15, "lambda_mult": 0.5},
                    )
                    llm = load_llm()
                    st.session_state.graph = build_graph(llm)
                    st.session_state.thread_id = str(uuid.uuid4())
                    st.session_state.ingested = True
                    st.success(f"✅ Ingested {len(chunks)} chunks")
                except Exception as e:
                    st.error(f"Error: {e}")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    if st.session_state.ingested:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #0d2818 0%, #0f3020 100%);
            border: 1px solid #238636;
            border-radius: 10px;
            padding: 12px 16px;
            text-align: center;
        ">
            <span style="color: #3fb950; font-weight: 600;">✅ Ready to Chat</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #1c1b1f 0%, #2d2b30 100%);
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 12px 16px;
            text-align: center;
        ">
            <span style="color: #8b949e; font-weight: 500;">⏳ Ingest a document to start</span>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.messages and st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Chat Interface ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything about your document..."):
    if not st.session_state.ingested:
        st.warning("Please ingest a document first using the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    graph = st.session_state.graph
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    stream_input = {
        "question": prompt,
        "generation": "",
        "document": [],
        "filter_documents": [],
        "unfilter_documents": [],
        "retry_count": 0,
    }

    with st.chat_message("assistant"):
        status = st.status("🧠 Thinking...", expanded=True)
        answer = ""

        node_info = {
            "retriever": ("🔍", "Retrieving relevant documents..."),
            "grader": ("⚖️", "Grading document relevance..."),
            "generator": ("✨", "Generating answer..."),
            "transformer": ("🔄", "Transforming query for better retrieval..."),
        }

        for stream_output in graph.stream(stream_input, config=config, stream_mode="updates"):
            for node_name, node_output in stream_output.items():
                icon, label = node_info.get(node_name, ("📌", node_name))
                status.update(label=f"{icon} {label}")

                if "generation" in node_output and node_output["generation"]:
                    answer = node_output["generation"]

        if not answer:
            answer = "Could not generate an answer. The document may not be relevant to your question."

        status.update(label="✅ Done!", state="complete", expanded=False)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
