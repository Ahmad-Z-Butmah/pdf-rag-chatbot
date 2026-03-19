from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever  




app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class Question(BaseModel):
    question: str

model = OllamaLLM(model="llama3.2")
template = """
You are an expert in answering questions about a pizza restaurant.
Here are some relevant reviews: {reviews}
Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model
@app.post("/ask")
async def ask_question(q: Question):
    try:
        reviews = retriever.invoke(q.question)
        result = chain.invoke({"reviews": reviews, "question": q.question})
        return {"answer": result}
    except Exception as e:
        return {"answer": f"❌ حدث خطأ في السيرفر: {str(e)}"}
