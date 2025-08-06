from langchain_huggingface import ChatHuggingFace,HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
# import sentence_transformers

load_dotenv()

embedding = HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")

documents = [
    "virat kohli is best",
    "rohit sharma is best",
    "m s dhoni is best",
    "Sachin tendulkar is best",
    "amitabh bhacchan is the best"
]

query = 'tell me about sachin'

doc_embeddings = embedding.embed_documents(documents)
query_embeddings = embedding.embed_query(query)

# print(cosine_similarity([query_embeddings],doc_embeddings))




