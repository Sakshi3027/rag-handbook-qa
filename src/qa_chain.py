"""
QA Chain - Handles question answering with citations and hallucination checks
Using LOCAL Ollama (no API needed!)
"""

import requests
import json
import os
from dotenv import load_dotenv
from vector_store import VectorStore

# Load environment variables
load_dotenv()


class QAChain:
    """Handles question answering with strict citation requirements"""
    
    def __init__(self, vector_store):
        """
        Initialize the QA chain
        
        Args:
            vector_store: VectorStore object for retrieving relevant chunks
        """
        self.vector_store = vector_store
        self.ollama_url = "http://localhost:11434/api/generate"
        self.model_name = "llama3.2"
        
    def create_prompt(self, question, context_chunks):
        """
        Create a prompt that enforces citations and prevents hallucination
        
        Args:
            question: User's question
            context_chunks: List of relevant document chunks
            
        Returns:
            Formatted prompt string
        """
        # Format context with source information
        context_text = ""
        for i, chunk in enumerate(context_chunks, 1):
            source = chunk.metadata.get('source', 'Unknown')
            page = chunk.metadata.get('page', '?')
            context_text += f"\n[Source {i}: {source}, Page {page}]\n{chunk.page_content}\n"
        
        prompt = f"""You are a helpful assistant that answers questions ONLY based on the provided context.

STRICT RULES:
1. ONLY use information from the context provided below
2. For EVERY claim you make, cite the source number in brackets [Source X]
3. If the context doesn't contain enough information to answer the question, respond EXACTLY with: "I don't have enough information in the provided documents to answer this question."
4. Do NOT use any external knowledge or make assumptions
5. Be concise and direct in your answer

CONTEXT:
{context_text}

QUESTION: {question}

ANSWER (with citations):"""
        
        return prompt
    
    def generate_with_ollama(self, prompt):
        """
        Generate response using local Ollama
        
        Args:
            prompt: The prompt to send to Ollama
            
        Returns:
            Generated text response
        """
        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False
                }
            )
            
            if response.status_code == 200:
                return response.json()['response']
            else:
                raise Exception(f"Ollama request failed: {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            raise Exception("Cannot connect to Ollama. Make sure Ollama is running (run 'ollama serve' in terminal)")
    
    def answer_question(self, question, k=4):
        """
        Answer a question using RAG with citations
        
        Args:
            question: User's question
            k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        print(f"\n{'='*60}")
        print(f"QUESTION: {question}")
        print(f"{'='*60}")
        
        # Step 1: Retrieve relevant chunks
        print(f"🔍 Retrieving relevant documents...")
        results = self.vector_store.similarity_search_with_score(question, k=k)
        
        if not results:
            return {
                'question': question,
                'answer': "I don't have enough information in the provided documents to answer this question.",
                'sources': [],
                'confidence': 'low'
            }
        
        # Extract chunks and scores
        chunks = [doc for doc, score in results]
        scores = [score for doc, score in results]
        
        print(f"✅ Found {len(chunks)} relevant chunks")
        print(f"📊 Relevance scores: {[f'{score:.3f}' for score in scores]}")
        
        # Step 2: Check if results are relevant enough
        # Lower scores are better for ChromaDB distance
        if scores[0] > 1.5:  # If best match is too far away
            return {
                'question': question,
                'answer': "I don't have enough information in the provided documents to answer this question.",
                'sources': [],
                'confidence': 'low'
            }
        
        # Step 3: Create prompt and generate answer
        print(f"🤖 Generating answer with local LLM (Ollama)...")
        prompt = self.create_prompt(question, chunks)
        
        try:
            answer = self.generate_with_ollama(prompt)
            
            # Check if model refused to answer
            if "don't have enough information" in answer.lower() or "cannot answer" in answer.lower():
                confidence = 'low'
            else:
                confidence = 'high' if scores[0] < 0.8 else 'medium'
            
            # Step 4: Prepare sources
            sources = []
            for i, chunk in enumerate(chunks, 1):
                sources.append({
                    'source_number': i,
                    'file': chunk.metadata.get('source', 'Unknown'),
                    'page': chunk.metadata.get('page', '?'),
                    'content': chunk.page_content,
                    'relevance_score': scores[i-1]
                })
            
            result = {
                'question': question,
                'answer': answer,
                'sources': sources,
                'confidence': confidence
            }
            
            print(f"✅ Answer generated successfully")
            print(f"📈 Confidence: {confidence}")
            
            return result
            
        except Exception as e:
            print(f"❌ Error generating answer: {e}")
            return {
                'question': question,
                'answer': f"Error generating answer: {str(e)}",
                'sources': [],
                'confidence': 'error'
            }
    
    def format_answer(self, result):
        """
        Format the answer for display
        
        Args:
            result: Dictionary from answer_question()
            
        Returns:
            Formatted string
        """
        output = f"\n{'='*60}\n"
        output += f"Q: {result['question']}\n"
        output += f"{'='*60}\n\n"
        output += f"A: {result['answer']}\n\n"
        
        if result['sources']:
            output += f"{'='*60}\n"
            output += f"SOURCES:\n"
            output += f"{'='*60}\n"
            for source in result['sources']:
                output += f"\n[Source {source['source_number']}] {source['file']} (Page {source['page']})\n"
                output += f"Relevance: {source['relevance_score']:.3f}\n"
                output += f"Content: {source['content'][:200]}...\n"
        
        output += f"\n{'='*60}\n"
        output += f"Confidence: {result['confidence'].upper()}\n"
        output += f"{'='*60}\n"
        
        return output


# Test function
if __name__ == "__main__":
    from document_loader import DocumentLoader
    
    print("=" * 60)
    print("TESTING QA CHAIN (LOCAL OLLAMA)")
    print("=" * 60)
    
    # Initialize or load vector store
    vector_store = VectorStore()
    try:
        vector_store.load_vectorstore()
    except ValueError:
        print("Creating new vector store...")
        loader = DocumentLoader()
        chunks = loader.process_documents()
        vector_store.create_vectorstore(chunks)
    
    # Initialize QA chain
    qa_chain = QAChain(vector_store)
    
    # Test questions
    test_questions = [
        "What is a normal heart rate?",
        "What is a dangerous heart rate?",
        "What is the capital of France?"  # Should say "I don't know"
    ]
    
    for question in test_questions:
        result = qa_chain.answer_question(question)
        print(qa_chain.format_answer(result))
        print("\n" + "="*60 + "\n")