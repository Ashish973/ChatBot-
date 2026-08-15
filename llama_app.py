from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers  import StrOutputParser

from langchain_ollama import ChatOllama

import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACKING_V2"] = "true"

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    ("user", "Question:{question}")
])

st.title("Chatbot using Ollama LLM")
input_text = st.text_input("Enter your question:")

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)
output_parser = StrOutputParser()

chain = prompt|llm|output_parser

if input_text:
    with st.spinner("Generating response..."):
        response = chain.invoke({
            "input_language": "English",
            "output_language": "English",
            "question": input_text
        })
    st.write("Response:", response)


