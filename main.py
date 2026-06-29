from fastapi import FastAPI
from pydantic import BaseModel
from services.vector_store import load_embeddings
from services.rag_query import ask
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# Load embeddings once on startup
@app.on_event("startup")
async def startup_event():
    load_embeddings()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    answer = ask(request.question)
    return QueryResponse(answer=answer)

@app.get("/health")
async def health():
    return {"status": "ok"}