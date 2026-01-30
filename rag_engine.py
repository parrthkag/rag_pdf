import os
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAI, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.runnables import RunnablePassthrough

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

CHROMA_DIR = "./chroma_db"


def process_pdf(file_path):
    """
    Loads PDF, splits text, stores embeddings in Chroma,
    and returns a retriever.
    """

    # 1. Load PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = splitter.split_documents(documents)

    # 3. Create / load vector store
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
        persist_directory=CHROMA_DIR
    )

    return vectorstore.as_retriever(search_kwargs={"k": 4})


def get_rag_chain(retriever):
    """
    Creates a modern RAG chain using LCEL.
    """

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Answer ONLY using the provided context. "
        "If the answer is not in the context, say you don't know.\n\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    rag_chain = (
        {
            "context": lambda x: retriever.invoke(x["input"]),
            "input": lambda x: x["input"],
            "chat_history": lambda x: x["chat_history"]
        }
        | prompt
        | llm
    )

    return rag_chain