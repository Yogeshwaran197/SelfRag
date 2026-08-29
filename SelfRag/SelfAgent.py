from transformers.models.audio_spectrogram_transformer import feature_extraction_audio_spectrogram_transformer
from transformers.models.audio_spectrogram_transformer import feature_extraction_audio_spectrogram_transformer
from transformers.models.audio_spectrogram_transformer import feature_extraction_audio_spectrogram_transformer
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
from langgraph.prebuilt.tool_node import ToolNode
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
    filter_documents : str
    unfitler_documents : str

graph = StateGraph(AgentState)


def retriever(state : AgentState) -> AgentState:

    question = state['question']
    response =  llm_with_tools.invoke(question)

    return {"douments" :  [response]}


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

    chain = prompt_grader | grader_llm | StrOutputParser()

    filtered_document = []
    unfiltered_document = []

    for doc in document:

        response = chain.invoke({
        "document": doc,
        "question": question
        })

        if response.binary_score == "yes":
            filtered_document.append(doc)
    \
        
        if response.binary_score == "no":
            unfiltered_document.append(doc)
        
        if unfiltered_document > 1:
            return {"unfilter_documents": unfiltered_document,"filter_documents":[], "question": question}
        else:
            return {"filter_documents": filtered_document,"unfilter_documents":[],"question": question}

def decide_to_generate(state : AgentState) -> str:

    unfiltered_documents = state['unfitler_documents']
    filtered_documents = state['filter_documents']

    if unfiltered_documents:
        print("documents not revelant")
        return "transform_query"
    if filtered_documents:
        print("documents are revelant")
        return "generate"


def generate(state : AgentState) -> AgentState:

    filtter_document = state['filter_documents']
    question = state['question']

    prompt = ChatPromptTemplate.from_template(
        """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
            Question: {question} 
            Context: {context} 
            Answer:"""
    )

    chain =  prompt | llm | StrOutputParser()

    response = chain.invoke({
        "question": question, "document" : filtter_document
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

    chain =  re_write_prompt | llm

    response = chain.invoke({
        "question": question, "documents": document
    })

    if response == "question not relevant.":
        return {"document":document, "question": response,  "generation": "Document not at all revelant" }
    else:
        return {"document":document, "question": response}


def should_contiue_tranform(state: AgentState) -> str:

    question = state['question']

    if question == "question not relevant.":
        return "retriever"
    else:
        return "end"


graph.add_node("retriever",retriever)
graph.add_node("grader", grader_node)
graph.add_node("generator", generate)
graph.add_node("transformer", trandform_query)


graph.add_edge(START, "retriever")
graph.add_edge("retriever","grader")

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
        "reteriever" : "retriever",
        "end" : END
    }
)

SRag =  graph.compile()

response = SRag.invoke({
    "question": "what is agents",
    "generartion" : str,
    "document": [],
    "filter_documents" : str,
    "unfitler_documents" : str
})

print(response)


    





     






    








    





