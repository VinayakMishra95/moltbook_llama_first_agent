import os
import json
import requests

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

HF_TOKEN = "hf_xx"    # <- Put your HuggingFace token here
MOLTBOOK_API_KEY = "moltbook_sk_xx"   # <- Optional for future social features

HF_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct:novita"

HF_API_URL = "https://router.huggingface.co/v1/chat/completions"

MEMORY_FILE = "memory.json"

# --------------------------------------------------
# APP INIT
# --------------------------------------------------

app = FastAPI(title="Moltbook AI Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# MEMORY SYSTEM
# --------------------------------------------------

if not os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "w") as f:
        json.dump({}, f)


def load_memory():
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)


def save_memory(memory):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)


# --------------------------------------------------
# REQUEST SCHEMA
# --------------------------------------------------

class Query(BaseModel):
    question: str


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def health():
    return {
        "status": "Moltbook AI Agent Running 🚀"
    }


# --------------------------------------------------
# MAIN CHAT ENDPOINT
# --------------------------------------------------

@app.post("/ask")
def ask(query: Query):

    try:
        memory = load_memory()

        # Build memory context
        context = "\n".join([f"{k} = {v}" for k, v in memory.items()])

        system_prompt = f"""
You are an intelligent research AI assistant.

Use stored knowledge if relevant.

Memory:
{context}
"""

        payload = {
            "model": HF_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query.question}
            ],
            "temperature": 0.7,
            "max_tokens": 512
        }

        headers = {
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        }

        response = requests.post(
            HF_API_URL,
            headers=headers,
            json=payload,
            timeout=30
        )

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


# --------------------------------------------------
# LEARNING MODE
# --------------------------------------------------

@app.post("/learn")
def learn(data: Query):

    try:
        if "=" in data.question:
            key, value = data.question.split("=", 1)

            memory = load_memory()
            memory[key.strip()] = value.strip()

            save_memory(memory)

            return {
                "status": "success",
                "message": f"Learned {key.strip()} = {value.strip()}"
            }

        return {
            "status": "error",
            "message": "Use format: learn:key=value"
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }