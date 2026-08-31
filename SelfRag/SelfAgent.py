import os
import requests
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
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
from bs4 import BeautifulSoup 
from langgraph.prebuilt.tool_node import ToolNode
from psycopg import Connection
from psycopg.rows import dict_row
from typing import TypedDict, List
from pydantic import BaseModel , Field
from dotenv import load_dotenv
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()


def pdfloader(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found at {pdf_path}")

    loader = PyPDFLoader(pdf_path)

    try:
        doc = loader.load()
        print(f"Length of pages {len(doc)}")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size = 1000,
            chunk_overlap = 100
        )
        spiltted_chunks = splitter.split_documents(doc)
        print(f"length of chunk: {len(spiltted_chunks)} ")
    except Exception as e:
        raise ValueError("Error while loading the file")
    
    return spiltted_chunks


def WebBase_Loader(url):
    urls = [url]
    all_pages =[]
    try:
        for url in urls:
            loader = WebBaseLoader(url)
            doc_list = loader.load()
            all_pages.extend(doc_list)
        print(f"Length of pages : {len(all_pages)}")
    except Exception as e:
        raise ValueError(f"Error while loading document {e}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 100
    ) 

    try:
        splitted_chunks = splitter.split_documents(all_pages)
        print(f"length of chunks: {len(splitted_chunks)}")
    except Exception as e:
        raise ValueError(f"Error while splitting documents")
    
    return splitted_chunks


document_type = input("SELECT DOCUMENT TYPE:\n TYPE 'pdf' or 'url' : ")

if document_type.strip().lower() == "pdf":
    path = input("Paste your file path : ").strip().strip('"').strip("'")
    chunks = pdfloader(path)
elif document_type.strip().lower() == "url":
    url = input("Paste your url : ").strip()
    chunks = WebBase_Loader(url)
else :
     raise ValueError(f"Invalid document type: '{document_type}'. Must be 'pdf' or 'url'.")
    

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


class AgentState(TypedDict):

    question : str
    generation : str
    document : List[str]
    filter_documents : List
    unfilter_documents : List
    retry_count: int

graph = StateGraph(AgentState)


def retriever_node(state : AgentState) -> AgentState:

    question = state['question']
    response =  retriever_tool.invoke(question)

    return {"document" :  [response]}



class grader_schema(BaseModel):
    binary_score : str = Field(..., description="yes or no , wheather given document is revelant to question or not")


grader_llm = llm.with_structured_output(grader_schema)

def grader_node(state : AgentState) -> AgentState:

    system = """You are a grader assessing relevance of a retrieved document to a user question.
                    It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
                    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.
                    Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question."""


    prompt_grader = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ])

    document = state['document']
    question = state['question']

    chain = prompt_grader | grader_llm 

    filter_documents = []
    unfilter_documents = []

    for doc in document:

        response = chain.invoke({
        "document": doc,
        "question": question
        })

        if response.binary_score == "yes":
            filter_documents.append(doc)
    
        if response.binary_score == "no":
            unfilter_documents.append(doc)
        
    return {
        "filter_documents": filter_documents,
        "unfilter_documents": unfilter_documents,
        "question": question
    }

def decide_to_generate(state : AgentState) -> str:

    filter_documents = state['filter_documents']

    if filter_documents:
        print("documents are revelant")
        return "generate"
    else:
        print("documents not revelant")
        return "transform_query"


def generate(state : AgentState) -> AgentState:

    filtter_documents = state['filter_documents']
    question = state['question']

    prompt = ChatPromptTemplate.from_template(
        """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
            Question: {question} 
            Context: {context} 
            Answer:"""
    )

    chain =  prompt | llm | StrOutputParser()

    response = chain.invoke({
        "question": question, "context" : filtter_documents
    })

    return { "generation" : response }

class GradeAnswer(BaseModel):
    """Binary score to assess answer addresses question."""

    binary_score: str = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )

def should_contiue_generation(state : AgentState) -> str:

    question = state['question']
    generation = state['generation']
    retry_count = state.get('retry_count', 0)

    if retry_count >= 3:
        print("Max retries reached, accepting current answer")
        return "userful"

    decider_llm = llm.with_structured_output(GradeAnswer)

    system = """You are a grader assessing whether an answer addresses / resolves a question \n 
        Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
        ]
    )
    
    chain =  answer_prompt | decider_llm
    
    response = chain.invoke({
        "question": question, "generation": generation
    })

    if response.binary_score == 'yes':
        return "userful"
    else:
        return "not_useful"


def trandform_query(state: AgentState) -> AgentState:

    question = state['question']
    document = state['document']
    retry_count = state.get('retry_count', 0) + 1   

    system = """You are a question re-writer that converts an input question into a better optimized version for vector store retrieval document.  
    You are given both a question and a document.  
    - First, check if the question is relevant to the document by identifying a connection or relevance between them.  
    - If there is a little relevancy, rewrite the question based on the semantic intent of the question and the context of the document.  
    - If no relevance is found, simply return this single word "question not relevant." dont return the entire phrase 
    Your goal is to ensure the rewritten question aligns well with the document for better retrieval."""
        
    re_write_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            (
                "human","""Here is the initial question: \n\n {question} \n,
                Here is the document: \n\n {documents} \n ,
                Formulate an improved question. if possible other return 'question not relevant'."""
            ),
        ])

    chain =  re_write_prompt | llm | StrOutputParser()

    response = chain.invoke({
        "question": question, "documents": document
    })

    if response.strip().lower()  == "question not relevant":
        return {"document":document, "question": response,  "generation": "Document not at all revelant", "retry_count": retry_count}
    else:
        return {"document":document, "question": response, "retry_count": retry_count}

def should_contiue_tranform(state: AgentState) -> str:

    question = state['question']
    retry_count = state.get('retry_count', 0)

    if retry_count >= 3:
        print("Max retries reached, giving up")
        return "query_not_at_all_relevant"
    if question.strip().lower() == "question not relevant":
        return "query_not_at_all_relevant"
    return "retriever"


graph.add_node("retriever",retriever_node)
graph.add_node("grader", grader_node)
graph.add_node("generator", generate)
graph.add_node("transformer", trandform_query)


graph.add_edge(START, "retriever")
graph.add_edge("retriever", "grader")

graph.add_conditional_edges(
    "grader",
    decide_to_generate,
    {
        "transform_query" : "transformer",
        "generate" : "generator"
    }
)

graph.add_conditional_edges(
    "generator",
    should_contiue_generation,
    {
        "userful" : END,
        "not_useful" : "transformer"
    }
)

graph.add_conditional_edges(
    "transformer",
    should_contiue_tranform,
    {
        "retriever" : "retriever",
        "query_not_at_all_relevant" : END
    }
)

conn = sqlite3.connect("selfrag.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

SRAG =  graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":

    config = {"configurable" : { "thread_id" : "yogi" } }

    print("=" * 60)
    print("SELF RAG AGENT")
    print("=" * 60)

    while True:
        user_input = input("Question : ")
        if user_input == "exit":
            break

        stream_input = { "question" : user_input,
            "generation" : "",
            "document": [],
            "filter_documents" : [],
            "unfilter_documents" : [],
            "retry_count": 0
        }
        
        for step in SRAG.stream(stream_input, config=config, stream_mode="updates"):
            for node_name, node_output in step.items():

                print(f"\n{node_name}")

                if "document" in node_output:
                    print(f"\n Documents : {node_output['document']}")
                if "generation" in node_output:
                    print(f"\n Answer : {node_output['generation']}")






     






    








    





