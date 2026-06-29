from google import genai
from dotenv import load_dotenv
from services.vector_store import search
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def get_embedding(text: str) -> list[float]:
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return result.embeddings[0].values

def ask(question: str) -> str:
    # Step 1 - Embed the question
    query_embedding = get_embedding(question)

    # Step 2 - Find similar chunks
    top_chunks = search(query_embedding)
    context = "\n\n".join(top_chunks)

    # Step 3 - Send to Gemini for beautified answer
    prompt = f"""You are a professional portfolio assistant for a software developer.
Answer the recruiter's question naturally and professionally.
Use only the provided resume context.
Keep it concise and friendly.
If context is empty, politely say you don't have that information.

Resume Context:
{context}

Recruiter's Question: {question}

Answer:"""

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt
    )
    return response.text