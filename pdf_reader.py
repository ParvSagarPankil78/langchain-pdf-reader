# --- Imports ---
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.llms import Ollama
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


# --- Load PDF ---
pdf_path = "ai_topic.pdf"
loader = PyPDFLoader(pdf_path)
pages = loader.load()

# --- Chunking ---
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(pages)

# --- Embeddings & Vector DB ---
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embeddings)
retriever = db.as_retriever()


# --- Local LLM (Gemma) ---
llm = Ollama(model="gemma:2b")   # gemma 2B


# --- Prompt Formatter ---
def format_prompt(inputs):
    context = "\n".join([d.page_content for d in inputs["context"]])
    question = inputs["question"]

    return f"""You are a helpful assistant.Use the provided PDF context to answer the question.
    If the answer is not in the PDF, say "Not found in the PDF".PDF Context:
    {context}
     Question: {question}
     Answer:"""


# --- RAG Chain ---
rag_chain = (
    RunnableParallel({
        "context": retriever,
        "question": RunnablePassthrough()
    })
    | format_prompt              
    | llm                        
)


# --- Q&A Loop ---
while True:
    query = input("\nAsk a question (or 'exit'): ")

    if query.lower() == "exit":
        break

    answer = rag_chain.invoke(query)
    print("\nAnswer:\n", answer)
