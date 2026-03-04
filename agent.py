import os
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# --------------------------------------------------
# FastAPI App
# --------------------------------------------------
app = FastAPI(title="MoltBook AI Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Environment Variable
# --------------------------------------------------
HF_TOKEN = "hf_xxxxxxxxxxxxxx"

if not HF_TOKEN:
    raise ValueError("HF_TOKEN environment variable not set.")

API_URL = "https://router.huggingface.co/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json",
}

# --------------------------------------------------
# Request Schema
# --------------------------------------------------
class Query(BaseModel):
    question: str


# --------------------------------------------------
# Health Check
# --------------------------------------------------
@app.get("/")
def health():
    return {"status": "Agent running 🚀"}


# --------------------------------------------------
# Ask Endpoint
# --------------------------------------------------
@app.post("/ask")
def ask(query: Query):
    try:
        payload = {
            "model": "meta-llama/Meta-Llama-3-8B-Instruct:novita",
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": query.question}
            ],
            "temperature": 0.7,
            "max_tokens": 512
        }

        response = requests.post(API_URL, headers=HEADERS, json=payload)

        print("STATUS:", response.status_code)
        print("RAW TEXT:", response.text)

        if response.status_code != 200:
            return {
                "status": "error",
                "details": response.text
            }

        result = response.json()

        answer = result["choices"][0]["message"]["content"]

        return {
            "status": "success",
            "answer": answer
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }