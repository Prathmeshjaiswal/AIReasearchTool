from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
st.header("Ask me anything....")

llm = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

query = st.text_input('Ask me here !')
if st.button('Get Answer'):
    result=model.invoke(query)
    st.write(result.content)

