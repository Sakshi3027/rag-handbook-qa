"""
Document Loader - Loads PDFs and splits them into chunks
"""

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os


class DocumentLoader:
    """Handles loading and splitting documents"""
    
    def __init__(self, data_path="data/"):
        """
        Initialize the document loader
        
        Args:
            data_path: Path to folder containing PDF files
        """
        self.data_path = data_path
        
    def load_documents(self):
        """
        Load all PDF documents from the data folder
        
        Returns:
            List of document objects
        """
        print(f"📂 Loading documents from {self.data_path}...")
        
        # Load all PDFs from the data folder
        loader = DirectoryLoader(
            self.data_path,
            glob="**/*.pdf",  # Find all PDF files
            loader_cls=PyPDFLoader,
            show_progress=True
        )
        
        documents = loader.load()
        print(f"✅ Loaded {len(documents)} document pages")
        
        return documents
    
    def split_documents(self, documents, chunk_size=1000, chunk_overlap=200):
        """
        Split documents into smaller chunks for better retrieval
        
        Args:
            documents: List of documents to split
            chunk_size: Size of each chunk (in characters)
            chunk_overlap: Overlap between chunks (helps maintain context)
            
        Returns:
            List of document chunks
        """
        print(f"✂️  Splitting documents into chunks...")
        
        # Create text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]  # Split on paragraphs first, then sentences
        )
        
        # Split the documents
        chunks = text_splitter.split_documents(documents)
        print(f"✅ Created {len(chunks)} chunks from documents")
        
        return chunks
    
    def process_documents(self):
        """
        Complete pipeline: load and split documents
        
        Returns:
            List of document chunks ready for embedding
        """
        documents = self.load_documents()
        chunks = self.split_documents(documents)
        return chunks


# Test function (we'll use this to verify it works)
if __name__ == "__main__":
    loader = DocumentLoader()
    chunks = loader.process_documents()
    
    if chunks:
        print("\n📊 Sample chunk:")
        print(f"Content: {chunks[0].page_content[:200]}...")
        print(f"Metadata: {chunks[0].metadata}")