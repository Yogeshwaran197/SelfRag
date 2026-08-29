from langgraph.graph import state
from pydantic.v1 import ListError
import os
import requests
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import  PostgresSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langchain_core.documents import Document
from psycopg import Connection
from psycopg.rows import dict_row
from typing import TypedDict, List
from pydantic import BaseModel , Field
from dotenv import load_dotenv

load_dotenv()

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
]

try:
    doc = [WebBaseLoader(urls).load for url in urls]
    doc_list = [item for sublist in doc for item in doc]
    print(f"Length of pages : {len(doc_list)}")
except Exception as e:
    raise ValueError(f"Error while loading document {e}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
) 

try:
    chunks = splitter.split_documents(doc_list)
    print(f"length og chunks: {len(chunks)}")
except Exception as e:
    raise ValueError(f"Error while splitting documents")


persist_directory = r"C:\Users\JANARTHAN\Downloads\SelfRag\SelfRag"
collection_name = "SelfRag"

embeddings = HuggingFaceEmbeddings(
    model_name = "BAAI/bge-m3"
)

try:
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    print("Vectorstore created succesfully")
except Exception as e:
    raise ValueError(f"Error while creating vectorstore")


retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" : 5,
        "fetch_k": 15,
        "lambda_mult": 0.5
    }
)

@tool
def retriever_tool(query):
    """Search and return relevant document chunks from the indexed blog posts about LLM agents, prompt engineering, and adversarial attacks on LLMs. Use this when the question relates to those topics."""

    doc =  retriever.invoke(query)

    if not doc:
        return "not revelant document"
       
    result = []
    for d in doc:
        result.append(f"Document : {d.page_content}")
    
    return "\n\n".join(result)

llm =  ChatGroq(
    model = "openai/gpt-oss-120b"
)

tools = [retriever_tool]

llm_with_tools = llm.bind_tools( tools)

class AgentState(TypedDict):

    question : str
    generation : str
    document : List[str]
    filler_documents : str
    unfiller_documents : str

graph = StateGraph(AgentState)


def retriever(state : AgentState) -> AgentState:

    question = state['question']
    response =  llm_with_tools.invoke(question)

    return {"douments" :  [response]}


class grader_schema(BaseModel):
    binary_score : str = Field(..., description="yes or no , wheather given document is revelant to question or not")


grader_llm = llm.with_structured_output(grader_schema)

def grader_node(State : AgentState) -> AgentState:

    question = state['question']
    document = state['documents']

    prompt = ChatPromptTemplate.from_messages(
        
    )





    





