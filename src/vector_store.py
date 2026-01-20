"""
Vector Store - Creates embeddings and stores them for semantic search
Using LOCAL embeddings (no API needed!)
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class VectorStore:
    """Handles embedding creation and vector storage"""
    
    def __init__(self, persist_directory="chroma_db"):
        """
        Initialize the vector store
        
        Args:
            persist_directory: Where to save the vector database
        """
        self.persist_directory = persist_directory
        
        # Initialize LOCAL HuggingFace embeddings (runs on your computer!)
        print("🚀 Initializing local embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",  # Small, fast, accurate model
            model_kwargs={'device': 'cpu'},  # Use CPU (works on all Macs)
            encode_kwargs={'normalize_embeddings': True}
        )
        print("✅ Local embedding model loaded!")
        
        self.vectorstore = None
        
    def create_vectorstore(self, chunks):
        """
        Create vector store from document chunks
        
        Args:
            chunks: List of document chunks to embed
            
        Returns:
            Chroma vectorstore object
        """
        print(f"🧠 Creating embeddings for {len(chunks)} chunks...")
        print("⏳ This will take ~30-60 seconds (running locally on your Mac)...")
        
        # Create vector store with embeddings
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        print(f"✅ Vector store created and saved to {self.persist_directory}")
        return self.vectorstore
    
    def load_vectorstore(self):
        """
        Load existing vector store from disk
        
        Returns:
            Chroma vectorstore object
        """
        if not os.path.exists(self.persist_directory):
            raise ValueError(f"❌ No vector store found at {self.persist_directory}")
        
        print(f"📂 Loading existing vector store from {self.persist_directory}...")
        
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        
        print("✅ Vector store loaded successfully")
        return self.vectorstore
    
    def similarity_search(self, query, k=4):
        """
        Search for similar documents
        
        Args:
            query: Question or search query
            k: Number of results to return
            
        Returns:
            List of relevant document chunks
        """
        if self.vectorstore is None:
            raise ValueError("❌ Vector store not initialized. Create or load one first.")
        
        print(f"🔍 Searching for: '{query}'")
        results = self.vectorstore.similarity_search(query, k=k)
        
        print(f"✅ Found {len(results)} relevant chunks")
        return results
    
    def similarity_search_with_score(self, query, k=4):
        """
        Search with relevance scores
        
        Args:
            query: Question or search query
            k: Number of results to return
            
        Returns:
            List of (document, score) tuples
        """
        if self.vectorstore is None:
            raise ValueError("❌ Vector store not initialized. Create or load one first.")
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results


# Test function
if __name__ == "__main__":
    from document_loader import DocumentLoader
    
    print("=" * 60)
    print("TESTING VECTOR STORE (LOCAL EMBEDDINGS)")
    print("=" * 60)
    
    # Load and process documents
    loader = DocumentLoader()
    chunks = loader.process_documents()
    
    # Create vector store
    vector_store = VectorStore()
    vector_store.create_vectorstore(chunks)
    
    # Test search
    print("\n" + "=" * 60)
    print("TESTING SEARCH")
    print("=" * 60)
    
    test_query = "What is a normal heart rate?"
    results = vector_store.similarity_search(test_query, k=3)
    
    print(f"\n📊 Top 3 results for: '{test_query}'")
    print("=" * 60)
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. Content: {doc.page_content[:200]}...")
        print(f"   Source: {doc.metadata.get('source', 'Unknown')} (Page {doc.metadata.get('page', '?')})")