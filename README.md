# 📚 RAG Handbook Q&A System

A production-ready **Retrieval-Augmented Generation (RAG)** system that answers questions from PDF documents with citations and hallucination prevention.

![RAG System Demo](https://img.shields.io/badge/Status-Production%20Ready-success)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- ✅ **Citation-Based Answers**: Every claim is backed by source citations
- ✅ **Hallucination Prevention**: Says "I don't know" when information isn't in documents
- ✅ **Local & Free**: Runs 100% locally with no API costs
- ✅ **Semantic Search**: Uses vector embeddings for intelligent document retrieval
- ✅ **Confidence Scoring**: Shows reliability of each answer
- ✅ **Beautiful Web UI**: Interactive Gradio interface
- ✅ **Source Transparency**: View exact document snippets used for answers

## Live Demo

![Demo Screenshot](screenshot.png)

*Ask questions and get cited answers from your documents!*

## Architecture
```
┌─────────────┐
│   PDFs      │
└──────┬──────┘
       │
       ↓
┌─────────────────────┐
│  Document Loader    │  ← Loads & splits PDFs
└──────┬──────────────┘
       │
       ↓
┌─────────────────────┐
│  Vector Store       │  ← Creates embeddings (HuggingFace)
│  (ChromaDB)         │
└──────┬──────────────┘
       │
       ↓
┌─────────────────────┐
│  QA Chain           │  ← Retrieves context + generates answer
│  (Ollama LLM)       │
└──────┬──────────────┘
       │
       ↓
┌─────────────────────┐
│  Gradio Web UI      │  ← User interaction
└─────────────────────┘
```

## Tech Stack

- **LLM**: Ollama (Llama 3.2) - Local inference
- **Embeddings**: HuggingFace (all-MiniLM-L6-v2) - Local embeddings
- **Vector DB**: ChromaDB - Fast similarity search
- **Framework**: LangChain - RAG orchestration
- **UI**: Gradio - Web interface
- **PDF Processing**: PyPDF - Document parsing

## Prerequisites

- Python 3.8+
- Ollama installed ([Download here](https://ollama.com))
- 4GB+ RAM recommended

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/rag-handbook-qa.git
cd rag-handbook-qa
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Ollama & Download Model

**Mac:**
```bash
# Download from https://ollama.com
# Or use Homebrew:
brew install ollama

# Pull the model
ollama pull llama3.2
```

**Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
```

**Windows:**
Download from [ollama.com/download](https://ollama.com/download)

### 5. Add Your Documents

Place your PDF files in the `data/` folder:
```bash
cp your_handbook.pdf data/
```

### 6. Launch the App
```bash
python src/app.py
```

Open your browser to `http://127.0.0.1:7860`

## Project Structure
```
rag-handbook-qa/
├── data/                      # Place your PDF files here
│   └── Normal Heart Rate.pdf
├── src/
│   ├── __init__.py
│   ├── document_loader.py     # PDF loading & chunking
│   ├── vector_store.py        # Embedding & vector storage
│   ├── qa_chain.py            # Question answering logic
│   └── app.py                 # Gradio web interface
├── chroma_db/                 # Vector database (auto-generated)
├── venv/                      # Virtual environment
├── .env                       # API keys (not tracked)
├── .gitignore
├── requirements.txt
└── README.md
```

## Configuration

### Using Different LLM Models

Edit `src/qa_chain.py` line 27:
```python
self.model_name = "llama3.2"  # Change to llama2, mistral, etc.
```

Available models: Run `ollama list` to see installed models

### Adjusting Chunk Size

Edit `src/document_loader.py` line 38:
```python
chunk_size=1000,      # Increase for more context
chunk_overlap=200     # Increase to preserve context between chunks
```

### Changing Relevance Threshold

Edit `src/qa_chain.py` line 97:
```python
if scores[0] > 1.5:  # Lower = stricter, Higher = more lenient
```

## How It Works

### 1. **Document Processing**
- Loads PDFs from `data/` folder
- Splits into ~1000 character chunks with 200 char overlap
- Preserves metadata (page numbers, source file)

### 2. **Embedding Creation**
- Uses `all-MiniLM-L6-v2` model (runs locally)
- Converts text chunks to 384-dimensional vectors
- Stores in ChromaDB for fast retrieval

### 3. **Question Answering**
- User asks a question
- Question is embedded using same model
- Top 4 most similar chunks retrieved
- Chunks sent to Llama 3.2 with strict prompt
- LLM generates answer with citations
- Confidence score calculated based on relevance

### 4. **Hallucination Prevention**
- Relevance threshold (1.5) filters irrelevant results
- Strict prompt enforces citation requirements
- Returns "I don't know" if confidence is low

## Testing

### Test Document Loader
```bash
python src/document_loader.py
```

### Test Vector Store
```bash
python src/vector_store.py
```

### Test QA Chain
```bash
python src/qa_chain.py
```

## Performance

- **Embedding Speed**: ~2 seconds for 38 chunks (local)
- **Query Response**: ~3-5 seconds (includes retrieval + generation)
- **Memory Usage**: ~2GB (model loaded in RAM)
- **Cost**: $0 (completely free!)

## Use Cases

- ✅ **Company Policy Q&A**: Answer employee questions from handbooks
- ✅ **Academic Research**: Query research papers with citations
- ✅ **Legal Document Analysis**: Search contracts and legal docs
- ✅ **Technical Documentation**: Navigate large codebases/docs
- ✅ **Customer Support**: Answer FAQs from knowledge bases

## Privacy & Security

- ✅ All processing happens locally
- ✅ No data sent to external APIs
- ✅ Documents never leave your machine
- ✅ No API keys required (except for API-based alternatives)

## Limitations

- Only processes PDF files (add support for .txt, .docx, etc.)
- English language only (model dependent)
- No OCR for image-based PDFs
- Limited by local hardware (RAM, CPU)

## Roadmap

- [ ] Support for .txt, .docx, .md files
- [ ] OCR for scanned PDFs
- [ ] Multi-language support
- [ ] Chat history/conversation memory
- [ ] Comparison mode (baseline vs RAG)
- [ ] Feedback loop for improving answers
- [ ] Deploy to cloud (Hugging Face Spaces)
- [ ] REST API endpoint

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [LangChain](https://www.langchain.com/) - RAG framework
- [Ollama](https://ollama.com/) - Local LLM inference
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [Gradio](https://www.gradio.app/) - UI framework
- [HuggingFace](https://huggingface.co/) - Embedding models

## Contact

Sakshi Chavan 
Project Link: [https://github.com/Sakshi3027/rag-handbook-qa](https://github.com/Sakshi3027/rag-handbook-qa)

---
