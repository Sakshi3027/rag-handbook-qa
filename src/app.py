"""
Gradio Web Interface for RAG Q&A System
"""

import gradio as gr
from document_loader import DocumentLoader
from vector_store import VectorStore
from qa_chain import QAChain
import os


class RAGApp:
    """Web application for the RAG Q&A system"""
    
    def __init__(self):
        """Initialize the RAG application"""
        self.vector_store = None
        self.qa_chain = None
        self.is_initialized = False
        
    def initialize_system(self):
        """Initialize or load the vector store and QA chain"""
        if self.is_initialized:
            return "✅ System already initialized!"
        
        try:
            # Try to load existing vector store
            self.vector_store = VectorStore()
            self.vector_store.load_vectorstore()
            message = "✅ Loaded existing vector store!"
            
        except ValueError:
            # Create new vector store if it doesn't exist
            message = "📂 No existing vector store found. Creating new one...\n"
            loader = DocumentLoader()
            chunks = loader.process_documents()
            
            self.vector_store = VectorStore()
            self.vector_store.create_vectorstore(chunks)
            message += "✅ Vector store created successfully!"
        
        # Initialize QA chain
        self.qa_chain = QAChain(self.vector_store)
        self.is_initialized = True
        
        return message
    
    def process_question(self, question):
        """
        Process a user question
        
        Args:
            question: User's question
            
        Returns:
            Tuple of (answer, sources_text, confidence)
        """
        if not self.is_initialized:
            init_msg = self.initialize_system()
            return init_msg, "", "System not initialized"
        
        if not question or question.strip() == "":
            return "Please enter a question.", "", ""
        
        # Get answer from QA chain
        result = self.qa_chain.answer_question(question)
        
        # Format answer
        answer = result['answer']
        
        # Format sources
        sources_text = ""
        if result['sources']:
            sources_text = "📚 **SOURCES:**\n\n"
            for source in result['sources']:
                sources_text += f"**[Source {source['source_number']}]** "
                sources_text += f"{source['file']} (Page {source['page']})\n"
                sources_text += f"*Relevance Score: {source['relevance_score']:.3f}*\n\n"
                sources_text += f"```\n{source['content'][:300]}...\n```\n\n"
                sources_text += "---\n\n"
        else:
            sources_text = "No sources available (question could not be answered from documents)"
        
        # Format confidence
        confidence_emoji = {
            'high': '🟢 HIGH',
            'medium': '🟡 MEDIUM',
            'low': '🔴 LOW',
            'error': '❌ ERROR'
        }
        confidence = confidence_emoji.get(result['confidence'], result['confidence'].upper())
        
        return answer, sources_text, confidence


# Create the Gradio interface
def create_interface():
    """Create and configure the Gradio interface"""
    
    app = RAGApp()
    
    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif;
    }
    .source-box {
        background-color: #f0f0f0;
        padding: 10px;
        border-radius: 5px;
        margin-top: 10px;
    }
    """
    
    with gr.Blocks(css=custom_css, title="RAG Handbook Q&A") as interface:
        gr.Markdown(
            """
            # 📚 RAG Handbook Q&A System
            
            Ask questions about your documents and get answers with citations!
            
            **Features:**
            - ✅ Answers based ONLY on your documents
            - ✅ Provides citations for every claim
            - ✅ Says "I don't know" when information isn't available
            - ✅ Shows source documents and relevance scores
            """
        )
        
        with gr.Row():
            with gr.Column(scale=2):
                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="e.g., What is a normal heart rate?",
                    lines=2
                )
                
                with gr.Row():
                    submit_btn = gr.Button("Ask Question", variant="primary", size="lg")
                    clear_btn = gr.Button("Clear", size="lg")
                
                confidence_output = gr.Textbox(
                    label="Confidence Level",
                    interactive=False
                )
            
            with gr.Column(scale=3):
                answer_output = gr.Textbox(
                    label="Answer",
                    lines=6,
                    interactive=False
                )
        
        with gr.Row():
            sources_output = gr.Markdown(
                label="Sources",
                value="Sources will appear here..."
            )
        
        gr.Markdown(
            """
            ---
            ### 💡 Tips:
            - Ask specific questions for better results
            - Check the confidence level and sources
            - If confidence is LOW, the answer might not be reliable
            
            ### 📁 Current Documents:
            Check the `data/` folder to see which PDFs are being used.
            """
        )
        
        # Event handlers
        submit_btn.click(
            fn=app.process_question,
            inputs=[question_input],
            outputs=[answer_output, sources_output, confidence_output]
        )
        
        clear_btn.click(
            fn=lambda: ("", "", "", ""),
            inputs=[],
            outputs=[question_input, answer_output, sources_output, confidence_output]
        )
        
        # Example questions
        gr.Examples(
            examples=[
                "What is a normal heart rate?",
                "What is a dangerous heart rate?",
                "What factors affect heart rate?",
                "What is the capital of France?"  # Should return "I don't know"
            ],
            inputs=question_input
        )
    
    return interface


# Launch the app
if __name__ == "__main__":
    print("=" * 60)
    print("LAUNCHING RAG Q&A WEB INTERFACE")
    print("=" * 60)
    
    interface = create_interface()
    interface.launch(
        share=False,  # Set to True if you want a public link
        server_name="127.0.0.1",
        server_port=7860
    )