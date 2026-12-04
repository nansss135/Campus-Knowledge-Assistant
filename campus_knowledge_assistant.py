import os
import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Campus AI | Knowledge Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

MODEL_NAME = "openai/gpt-oss-20b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_PDF = "college info.pdf"
TOP_K = 3


# =========================================================
# 2. CUSTOM UI DESIGN
# =========================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: #090d19;
    color: #f1f5f9;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 5rem;
}

/* Hide branding */

#MainMenu, footer {
    visibility: hidden;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #101629;
    border-right: 1px solid #252e48;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: white;
}

/* Sidebar brand */

.brand {
    background: linear-gradient(135deg, #202d55, #30235e);
    border: 1px solid #45417e;
    border-radius: 16px;
    padding: 17px;
    margin-bottom: 22px;
}

.brand-title {
    font-size: 20px;
    font-weight: 800;
    color: white;
}

.brand-subtitle {
    font-size: 12px;
    color: #aab7dc;
    margin-top: 5px;
}

/* Hero */

.hero {
    background: linear-gradient(
        115deg,
        #4935c9 0%,
        #7042d8 48%,
        #087fba 100%
    );
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 22px;
    padding: 34px;
    margin-bottom: 25px;
    box-shadow: 0 12px 40px rgba(64, 55, 180, 0.17);
}

.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.25);
    color: white;
    border-radius: 30px;
    padding: 6px 13px;
    font-size: 11px;
    letter-spacing: 1px;
    margin-bottom: 14px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #e2e8ff;
    font-size: 15px;
    margin-top: 10px;
    margin-bottom: 0;
    line-height: 1.7;
}

/* Section heading */

.section-title {
    color: #f1f5f9;
    font-size: 20px;
    font-weight: 750;
    margin-top: 28px;
    margin-bottom: 15px;
}

/* Statistics */

.stat-card {
    background: linear-gradient(145deg, #151e35, #11182a);
    border: 1px solid #293653;
    border-radius: 17px;
    padding: 19px;
    min-height: 115px;
}

.stat-icon {
    font-size: 22px;
    margin-bottom: 7px;
}

.stat-number {
    font-size: 27px;
    font-weight: 800;
    color: #c5c9ff;
}

.stat-label {
    color: #8998bb;
    font-size: 11px;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* Document card */

.document-card {
    background: #121c32;
    border: 1px solid #2c3b5d;
    border-radius: 13px;
    padding: 15px 18px;
    margin-top: 17px;
    color: #c7d2ed;
    font-size: 14px;
}

/* Status */

.status-card {
    background: #102b25;
    border: 1px solid #1c7555;
    color: #80e5b4;
    padding: 13px 16px;
    border-radius: 12px;
    margin: 15px 0;
}

/* Suggestion cards */

div.stButton > button {
    width: 100%;
    min-height: 55px;
    text-align: left;
    justify-content: flex-start;
    background: #151e34;
    color: #e2e8f0;
    border: 1px solid #2b3957;
    border-radius: 13px;
    padding: 12px 15px;
    font-weight: 550;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: #202c4c;
    color: white;
    border-color: #8172ed;
}

/* Primary buttons */

div.stButton > button[kind="primary"] {
    background: linear-gradient(110deg, #6546dc, #8b5cf6);
    color: white;
    border: none;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background: #141d32;
    border: 1px solid #293653;
    border-radius: 16px;
    padding: 15px;
    margin-bottom: 13px;
}

/* Chat input */

[data-testid="stChatInput"] {
    background: #141d32;
    border: 1px solid #374466;
    border-radius: 15px;
}

[data-testid="stChatInput"] textarea {
    color: white !important;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: #151e34;
    border: 1px dashed #6556c9;
    border-radius: 13px;
    padding: 12px;
}

/* Source chips */

.src-chip {
    display: inline-block;
    background: #222c51;
    color: #c3ceff;
    border: 1px solid #3d4c85;
    border-radius: 30px;
    padding: 5px 12px;
    font-size: 11px;
    margin: 3px;
}

/* Expanders */

[data-testid="stExpander"] {
    background: #141d32;
    border: 1px solid #2b3957;
    border-radius: 12px;
}

/* Dividers */

hr {
    border-color: #28344e;
}

/* Captions */

.stCaption {
    color: #94a3b8;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. PROMPT TEMPLATE
# =========================================================

PROMPT = PromptTemplate(
    input_variables=["context", "history", "question"],
    template="""
You are a helpful Campus Knowledge Assistant.

Answer using only the information provided in the context.

Instructions:
1. Give simple, clear and structured answers.
2. Use bullet points when useful.
3. Never invent information.
4. If the answer is unavailable, say it was not found in the documents.
5. Use chat history only for understanding follow-up questions.
6. Give one final answer.

Chat History:
{history}

Context:
{context}

Question:
{question}

Answer:
"""
)


# =========================================================
# 4. BACKEND FUNCTIONS
# =========================================================

@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL
    )


@st.cache_resource(show_spinner=False)
def build_vector_store(file_bytes, file_hash):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp:

        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        documents = PyPDFLoader(tmp_path).load()

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if not documents:
        raise ValueError("No readable content found in the PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Could not extract text from this PDF.")

    store = Chroma.from_documents(
        documents=chunks,
        embedding=load_embeddings(),
        collection_name=f"docs_{file_hash[:16]}"
    )

    return store, len(documents), len(chunks)


def get_llm(api_key, temperature):

    return ChatGroq(
        model=MODEL_NAME,
        temperature=temperature,
        groq_api_key=api_key
    )


def format_history(messages):

    recent = messages[-6:]

    return "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: "
        f"{m['content']}"
        for m in recent
    ) or "None"


# =========================================================
# 5. SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# =========================================================
# 6. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-title">🎓 Campus AI</div>
        <div class="brand-subtitle">
            Intelligent College Knowledge System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🔐 API Configuration")

    env_key = os.getenv("GROQ_API_KEY")

    if not env_key:
        try:
            env_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            env_key = None

    key_input = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="Enter your Groq API key",
    )

    groq_api_key = key_input or env_key

    st.divider()

    st.markdown("### 📂 Knowledge Source")

    uploaded = st.file_uploader(
        "Upload college PDF",
        type=["pdf"]
    )

    st.caption("Upload a PDF containing your college information.")

    st.divider()

    st.markdown("### ⚙️ Assistant Settings")

    temperature = st.slider(
        "Response creativity",
        0.0,
        1.0,
        0.0,
        0.1
    )

    show_sources = st.toggle(
        "Show retrieved sources",
        value=True
    )

    st.divider()

    st.markdown("### 📊 Retrieval Settings")

    st.info(
        f"Embedding Model: {EMBED_MODEL}\n\n"
        f"Retrieval Chunks: {TOP_K}"
    )

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    st.caption("Powered by Groq • LangChain • Chroma")


# =========================================================
# 7. MAIN HERO
# =========================================================

st.markdown("""
<div class="hero">

    <div class="hero-badge">
        ✦ AI POWERED KNOWLEDGE SYSTEM
    </div>

    <h1>Campus Knowledge Assistant</h1>

    <p>
        Your intelligent college companion.
        Discover information about admissions, courses,
        fees, academic policies and more — all in one place.
    </p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 8. DOCUMENT SELECTION
# =========================================================

if uploaded is not None:

    pdf_bytes = uploaded.getvalue()
    pdf_name = uploaded.name

elif os.path.exists(DEFAULT_PDF):

    with open(DEFAULT_PDF, "rb") as pdf_file:
        pdf_bytes = pdf_file.read()

    pdf_name = DEFAULT_PDF

else:

    st.info(
        "📄 Upload your college PDF from the sidebar to get started."
    )

    st.markdown("### ✨ What can Campus AI help with?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-icon">🎓</div>
            <b>Admissions</b>
            <p>Explore admission procedures and eligibility.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-icon">📚</div>
            <b>Academics</b>
            <p>Find courses and academic information.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-icon">💰</div>
            <b>Fees</b>
            <p>Find available fee-related information.</p>
        </div>
        """, unsafe_allow_html=True)

    st.stop()


# =========================================================
# 9. API KEY VALIDATION
# =========================================================

if not groq_api_key:

    st.error(
        "Groq API key not found. Enter it in the sidebar "
        "or add GROQ_API_KEY to your .env file."
    )

    st.stop()


# =========================================================
# 10. PROCESS DOCUMENT
# =========================================================

file_hash = hashlib.md5(pdf_bytes).hexdigest()

if st.session_state.get("active_doc") != file_hash:

    st.session_state.active_doc = file_hash
    st.session_state.messages = []

with st.spinner("🧠 Preparing your knowledge base..."):

    try:

        vector_store, n_pages, n_chunks = build_vector_store(
            pdf_bytes,
            file_hash
        )

    except Exception as error:

        st.error(f"Document processing failed: {error}")
        st.stop()


llm = get_llm(groq_api_key, temperature)


# =========================================================
# 11. DASHBOARD STATISTICS
# =========================================================

st.markdown(
    '<div class="section-title">📊 Knowledge Base Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">📄</div>
        <div class="stat-number">{n_pages}</div>
        <div class="stat-label">DOCUMENT PAGES</div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">🧩</div>
        <div class="stat-number">{n_chunks}</div>
        <div class="stat-label">TEXT CHUNKS</div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">🎯</div>
        <div class="stat-number">{TOP_K}</div>
        <div class="stat-label">TOP-K RETRIEVAL</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown(
    f"""
    <div class="document-card">
        🟢 <b>Knowledge Base Active</b>
        &nbsp; | &nbsp;
        📎 {pdf_name}
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 12. SUGGESTED QUESTIONS
# =========================================================

st.markdown(
    '<div class="section-title">💡 Explore Campus Information</div>',
    unsafe_allow_html=True
)

suggested_questions = [

    "🎓  What is the admission process?",

    "📘  What courses does the college offer?",

    "💰  What is the fee structure?",

    "📅  What is the attendance requirement?"

]

col1, col2 = st.columns(2)

for index, label in enumerate(suggested_questions):

    with col1 if index % 2 == 0 else col2:

        question_text = label.split("  ", 1)[1]

        if st.button(
            label,
            key=f"suggest_{index}",
            use_container_width=True
        ):

            st.session_state.pending_question = question_text
            st.rerun()


# =========================================================
# 13. CHAT INTERFACE
# =========================================================

st.markdown(
    '<div class="section-title">💬 Chat with Campus AI</div>',
    unsafe_allow_html=True
)

st.caption(
    "Ask questions about your college documents. "
    "Answers are generated using retrieved document information."
)


# Display previous messages

for message in st.session_state.messages:

    avatar = (
        "🧑‍🎓"
        if message["role"] == "user"
        else "🎓"
    )

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):

        st.markdown(message["content"])

        if show_sources and message.get("sources"):

            source_html = "".join(
                f'<span class="src-chip">📄 Page {page}</span>'
                for page in message["sources"]
            )

            st.markdown(
                source_html,
                unsafe_allow_html=True
            )

        if show_sources and message.get("excerpts"):

            with st.expander("🔍 View Retrieved Passages"):

                for index, excerpt in enumerate(
                    message["excerpts"],
                    1
                ):

                    st.markdown(
                        f"**Passage {index} — Page {excerpt['page']}**"
                    )

                    st.write(excerpt["text"])

                    st.divider()


# =========================================================
# 14. USER QUESTION
# =========================================================

typed_question = st.chat_input(
    "Ask anything about your college..."
)

question = (
    st.session_state.pending_question
    or typed_question
)

st.session_state.pending_question = None


# =========================================================
# 15. GENERATE RESPONSE
# =========================================================

if question:

    question = question.strip()

    if question:

        history_text = format_history(
            st.session_state.messages
        )

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="🎓"):

            try:

                with st.spinner("🔍 Searching college documents..."):

                    results = vector_store.similarity_search_with_score(
                        question,
                        k=TOP_K
                    )

                results = sorted(
                    results,
                    key=lambda item: item[1]
                )

                docs = [
                    document
                    for document, score in results
                ]

                scores = [
                    round(
                        100 / (1 + max(float(score), 0)),
                        1
                    )
                    for document, score in results
                ]

                context = "\n\n".join(

                    f"[Passage {index} | Page "
                    f"{(doc.metadata.get('page', 0) or 0) + 1}]\n"
                    f"{doc.page_content}"

                    for index, doc in enumerate(docs, 1)
                )

                prompt = PROMPT.format(
                    context=context,
                    history=history_text,
                    question=question
                )

                def token_stream():

                    for chunk in llm.stream(prompt):

                        if chunk.content:
                            yield chunk.content

                answer = st.write_stream(token_stream())

                pages = (
                    [(docs[0].metadata.get("page", 0) or 0) + 1]
                    if docs else []
                )

                excerpts = []

                for doc in docs:

                    excerpts.append({
                        "page": (
                            doc.metadata.get("page", 0) or 0
                        ) + 1,
                        "text": doc.page_content
                    })

                if show_sources and pages:

                    st.markdown("**📚 Best matching source:**")

                    st.markdown(
                        f'<span class="src-chip">'
                        f'🏆 Page {pages[0]}'
                        f'</span>',
                        unsafe_allow_html=True
                    )

                    with st.expander(
                        "🔍 View Top 3 Retrieved Passages"
                    ):

                        for index, doc in enumerate(docs, 1):

                            page = (
                                doc.metadata.get("page", 0) or 0
                            ) + 1

                            st.markdown(
                                f"**Passage {index} | Page {page}**"
                            )

                            st.caption(
                                f"Similarity score: {scores[index - 1]}%"
                            )

                            st.write(doc.page_content)

                            st.divider()

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": pages,

                    "excerpts": excerpts

                })

            except Exception as error:

                st.error(f"Something went wrong: {error}")


# =========================================================
# 16. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    padding:15px;
    color:#7f8da9;
    font-size:12px;
">

    🎓 <b>Campus Knowledge Assistant</b>

    <br><br>

    Built with Python • Streamlit • LangChain • Groq • Chroma

    <br>

    Intelligent information retrieval for campus knowledge.

</div>
""", unsafe_allow_html=True)