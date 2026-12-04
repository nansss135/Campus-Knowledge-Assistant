# 🎓 Campus Knowledge Assistant

An AI-powered college information chatbot that helps students find answers to college-related questions using uploaded documents.

## 📌 About the Project

Campus Knowledge Assistant is a document-based AI chatbot built using **Retrieval-Augmented Generation (RAG)**. It allows users to upload college documents in PDF and TXT formats and ask questions about their content.

The system retrieves relevant information from the uploaded documents and uses Google Gemini to generate context-based answers with source references.

## ✨ Features

- 🤖 AI-powered question-answering system
- 📄 Supports PDF and TXT document uploads
- 🔍 Retrieval-Augmented Generation (RAG)
- 🧠 Semantic search using vector embeddings
- 💬 Interactive chatbot interface
- 📚 Source references for generated answers
- ⚙️ Customizable chunk size and chunk overlap
- 📊 Knowledge base statistics
- 📂 Support for sample documents and custom uploads

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| LangChain | RAG pipeline |
| Google Gemini | AI-generated responses |
| Vector Database | Document retrieval |
| PDF / TXT | Document processing |

## 📁 Project Structure

```text
Campus-Knowledge-Assistant/
│
├── app.py
├── .env
├── .gitignore
├── requirements.txt
│
├── src/
│   ├── config.py
│   ├── loader.py
│   └── rag.py
│
└── docs/
    └── Sample college documents
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Campus-Knowledge-Assistant.git
```

### 2. Navigate to the Project Folder

```bash
cd Campus-Knowledge-Assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv newenv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
newenv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Google Gemini API Key

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Replace `your_google_gemini_api_key` with your actual API key.

### 7. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🚀 How It Works

1. Open the Campus Knowledge Assistant application.
2. Upload college documents or select sample documents.
3. Configure document chunk size and overlap.
4. Build the knowledge index.
5. Enter a college-related question in the chatbot.
6. The RAG system retrieves relevant document information.
7. Google Gemini generates an answer based on the retrieved context.
8. View the answer along with its source references.

## 🎯 Project Objective

The main objective of this project is to simplify access to college-related information by creating an intelligent chatbot that can understand and retrieve information from college documents.

## 🔮 Future Enhancements

- User authentication
- Chat history management
- Support for additional document formats
- Improved document retrieval
- Deployment as a web application
- Multilingual question answering

## 👩‍💻 Author

**Nandani Rajput**

B.Tech Computer Science and Engineering

---

⭐ If you find this project useful, consider giving the repository a star!
