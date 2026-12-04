import os
import streamlit as st

from src import config, loader, rag


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Campus Knowledge Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS - NEW CHATGPT STYLE UI
# =====================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #ffffff;
    color: #202123;
}

/* Remove default top padding */
.block-container {
    padding-top: 2rem;
    max-width: 1050px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #f7f7f8;
    border-right: 1px solid #e5e5e5;
}

[data-testid="stSidebar"] > div {
    padding-top: 25px;
}

/* Sidebar heading */
.sidebar-heading {
    font-size: 21px;
    font-weight: 700;
    color: #202123;
    margin-bottom: 5px;
}

.sidebar-caption {
    font-size: 13px;
    color: #777;
    margin-bottom: 25px;
}

/* Main heading */
.main-heading {
    font-size: 36px;
    font-weight: 700;
    color: #202123;
    text-align: center;
    margin-top: 55px;
    margin-bottom: 8px;
}

.main-subtitle {
    text-align: center;
    color: #777;
    font-size: 15px;
    margin-bottom: 35px;
}

/* Welcome card */
.welcome-card {
    background: #f7f7f8;
    border: 1px solid #e8e8e8;
    border-radius: 16px;
    padding: 25px;
    margin: 20px 0;
}

.welcome-card h3 {
    color: #202123;
    margin-bottom: 8px;
}

.welcome-card p {
    color: #666;
    font-size: 14px;
    line-height: 1.7;
}

/* Suggestion cards */
.suggestion-card {
    background: #ffffff;
    border: 1px solid #e5e5e5;
    border-radius: 13px;
    padding: 16px;
    min-height: 85px;
    margin-bottom: 12px;
    transition: 0.2s;
}

.suggestion-card:hover {
    background: #f7f7f8;
    border-color: #bdbdbd;
}

.suggestion-title {
    font-size: 14px;
    font-weight: 600;
    color: #303030;
}

.suggestion-desc {
    font-size: 12px;
    color: #888;
    margin-top: 5px;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    border: 1px solid #dedede;
    background: white;
    color: #202123;
    font-weight: 500;
    padding: 10px 15px;
    transition: 0.2s;
}

.stButton > button:hover {
    border-color: #777;
    background: #f7f7f8;
    color: #202123;
}

/* Primary buttons */
.stButton > button[kind="primary"] {
    background: #202123;
    color: white;
    border: none;
}

.stButton > button[kind="primary"]:hover {
    background: #383838;
    color: white;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    padding: 15px 10px;
}

/* Chat input */
[data-testid="stChatInput"] {
    border-radius: 15px;
}

/* Metric cards */
.metric-card {
    background: #f7f7f8;
    border: 1px solid #ededed;
    padding: 20px;
    border-radius: 13px;
    text-align: center;
}

.metric-number {
    font-size: 27px;
    font-weight: 700;
    color: #202123;
}

.metric-label {
    font-size: 13px;
    color: #777;
}

/* Document section */
.document-box {
    background: #f7f7f8;
    border: 1px solid #e8e8e8;
    padding: 18px;
    border-radius: 12px;
    margin-top: 20px;
}

/* Divider */
hr {
    border-color: #eeeeee;
}

/* Footer */
.footer {
    text-align: center;
    color: #999;
    font-size: 12px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "store" not in st.session_state:
    st.session_state.store = None

if "files" not in st.session_state:
    st.session_state.files = []

if "n_chunks" not in st.session_state:
    st.session_state.n_chunks = 0

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# =====================================================
# 4. API KEY CHECK
# =====================================================

if not os.getenv("GOOGLE_API_KEY"):
    st.error(
        "GOOGLE_API_KEY not found. "
        "Add your API key to the .env file and restart."
    )
    st.stop()


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-heading">🎓 Campus AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-caption">'
        'Your college information assistant'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📚 Knowledge Base")

    mode = st.radio(
        "Document source",
        ["Use sample documents", "Upload my own documents"]
    )

    uploaded = []

    if mode == "Upload my own documents":

        uploaded = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True
        )

    st.divider()

    st.markdown("### ⚙️ Settings")

    chunk_size = st.slider(
        "Chunk Size",
        200,
        2000,
        config.CHUNK_SIZE,
        100
    )

    chunk_overlap = st.slider(
        "Chunk Overlap",
        0,
        500,
        config.CHUNK_OVERLAP,
        50
    )

    top_k = st.slider(
        "Number of Results",
        1,
        10,
        config.TOP_K
    )

    st.divider()

    build = st.button(
        "🚀 Build Knowledge Index",
        use_container_width=True,
        type="primary"
    )

    st.divider()

    st.markdown("### 📊 Knowledge Base Status")

    if st.session_state.store is not None:

        st.success("Knowledge Base Ready")

        st.write(f"📄 Documents: {len(st.session_state.files)}")
        st.write(f"🧩 Text Chunks: {st.session_state.n_chunks}")

        with st.expander("View indexed documents"):

            for file in st.session_state.files:
                st.write("📄", file)

    else:

        st.info("No knowledge base created yet.")

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):

        st.session_state.history = []
        st.session_state.pending_question = None

        st.rerun()

    st.markdown("---")

    st.caption("Powered by Google Gemini & LangChain")


# =====================================================
# 6. BUILD KNOWLEDGE INDEX
# =====================================================

if build:

    if chunk_overlap >= chunk_size:

        st.sidebar.error(
            "Chunk overlap must be smaller than chunk size."
        )

    else:

        try:

            with st.spinner("Processing documents and building knowledge base..."):

                if mode == "Upload my own documents":

                    if not uploaded:
                        raise ValueError(
                            "Please upload at least one document."
                        )

                    docs = loader.load_uploaded(uploaded)

                else:

                    docs = loader.load_folder(config.DOCS_DIR)

                chunks = loader.split_documents(
                    docs,
                    chunk_size,
                    chunk_overlap
                )

                new_store = rag.build_vectorstore(chunks)

                st.session_state.store = new_store

                st.session_state.files = sorted({
                    d.metadata["source"] for d in docs
                })

                st.session_state.n_chunks = len(chunks)

                st.session_state.history = []

            st.success("Knowledge base created successfully!")

            st.rerun()

        except Exception as e:

            st.sidebar.error(f"Could not build index: {e}")


# =====================================================
# 7. WELCOME SCREEN
# =====================================================

if st.session_state.store is None:

    st.markdown(
        '<div class="main-heading">What can I help you with?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subtitle">'
        'Ask anything about your college, courses, admissions and more.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="welcome-card">
            <h3>👋 Welcome to Campus Knowledge Assistant</h3>
            <p>
                Your intelligent college assistant is ready to help.
                First, create your knowledge base using the sidebar.
                Upload your college documents or use the sample documents
                to get started.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### ✨ What you can do")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            """
            <div class="suggestion-card">
                <div class="suggestion-title">📚 College Information</div>
                <div class="suggestion-desc">
                    Get information from your college documents.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="suggestion-card">
                <div class="suggestion-title">🔍 Smart Search</div>
                <div class="suggestion-desc">
                    Find relevant information quickly.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            """
            <div class="suggestion-card">
                <div class="suggestion-title">🤖 AI Assistant</div>
                <div class="suggestion-desc">
                    Ask questions and get document-based answers.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.stop()


# =====================================================
# 8. MAIN CHAT INTERFACE
# =====================================================

files = st.session_state.files

# Header

st.markdown(
    """
    <div style="margin-bottom:25px;">
        <h2 style="color:#202123; margin-bottom:4px;">
            🎓 Campus Knowledge Assistant
        </h2>
        <p style="color:#888; font-size:14px;">
            Your personal AI-powered college assistant
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 9. KNOWLEDGE BASE METRICS
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-number">{len(files)}</div>
            <div class="metric-label">Documents Indexed</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-number">{st.session_state.n_chunks}</div>
            <div class="metric-label">Text Chunks</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-number">{top_k}</div>
            <div class="metric-label">Search Results</div>
        </div>
        """,
        unsafe_allow_html=True
    )


if len(files) < 3:

    st.warning(
        "The assignment expects at least 3 documents."
    )


st.markdown(
    f"""
    <div class="document-box">
        <b>📂 Active Knowledge Base</b>
        <p style="color:#777; margin-bottom:0;">
            {len(files)} documents successfully indexed and ready.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 10. SUGGESTED QUESTIONS
# =====================================================

if not st.session_state.history:

    st.markdown("### 💡 Try asking")

    questions = [
        "What is the admission process?",
        "What courses does the college offer?",
        "What is the fee structure?",
        "What is the minimum attendance required for exams?"
    ]

    col1, col2 = st.columns(2)

    for index, question in enumerate(questions):

        with col1 if index % 2 == 0 else col2:

            if st.button(
                question,
                key=f"suggestion_{index}",
                use_container_width=True
            ):

                st.session_state.pending_question = question

                st.rerun()


# =====================================================
# 11. CHAT HISTORY
# =====================================================

st.markdown("---")

for turn in st.session_state.history:

    if turn["role"] == "user":

        with st.chat_message("user", avatar="🧑‍🎓"):

            st.markdown(turn["content"])

    else:

        with st.chat_message("assistant", avatar="🎓"):

            st.markdown(turn["content"])

            sources = turn.get("sources", [])

            if sources:

                st.markdown("**📚 Sources:**")

                for source in sources:

                    st.caption(f"📄 {source}")

            excerpts = turn.get("excerpts", [])

            if excerpts:

                with st.expander("View retrieved document excerpts"):

                    for excerpt in excerpts:

                        st.markdown(
                            f"**Source:** {excerpt.get('source', 'Unknown')}"
                        )

                        st.markdown(
                            f"**Distance:** {excerpt.get('distance', 'N/A')}"
                        )

                        st.write(excerpt.get("text", ""))

                        st.divider()


# =====================================================
# 12. CHAT INPUT
# =====================================================

typed_question = st.chat_input(
    "Message Campus Knowledge Assistant..."
)

question = (
    st.session_state.pending_question
    or typed_question
)

st.session_state.pending_question = None


# =====================================================
# 13. GENERATE AI RESPONSE
# =====================================================

if question:

    question = question.strip()

    if question:

        st.session_state.history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user", avatar="🧑‍🎓"):

            st.markdown(question)

        with st.chat_message("assistant", avatar="🎓"):

            try:

                with st.spinner("🔍 Searching college knowledge base..."):

                    result = rag.answer_question(
                        st.session_state.store,
                        question,
                        k=top_k
                    )

                answer = result["answer"]

                sources = result["sources"]

                excerpts = result["excerpts"]

                st.markdown(answer)

                if sources:

                    st.markdown("**📚 Sources:**")

                    for source in sources:

                        st.caption(f"📄 {source}")

                if excerpts:

                    with st.expander("View retrieved document excerpts"):

                        for excerpt in excerpts:

                            st.markdown(
                                f"**Source:** {excerpt.get('source', 'Unknown')}"
                            )

                            st.markdown(
                                f"**Distance:** {excerpt.get('distance', 'N/A')}"
                            )

                            st.write(excerpt.get("text", ""))

                            st.divider()

                st.session_state.history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "excerpts": excerpts
                })

            except Exception as e:

                st.error(f"Something went wrong: {e}")

        st.rerun()


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        🎓 Campus Knowledge Assistant
        <br>
        Built with Python, Streamlit, LangChain and RAG.
    </div>
    """,
    unsafe_allow_html=True
)