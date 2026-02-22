from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests, json

# ================================
# CONFIG
# ================================
HF_API_URL = "https://api-inference.huggingface.co/models/google/flan-t5-base"
HF_API_KEY = "YOUR_HF_TOKEN"   # <<< Replace with your HuggingFace API token
headers = {"Authorization": f"Bearer {HF_API_KEY}"}

# ================================
# FASTAPI APP
# ================================
app = FastAPI(
    title="Student AI Assistant",
    description="AI-powered assistant for Q&A, quizzes, flashcards, learning paths.",
    version="1.0.0"
)

# Allow frontend to talk to backend (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # for development, allow all
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================================
# DATA MODELS
# ================================
class Question(BaseModel):
    question: str

class QuizRequest(BaseModel):
    subject: str
    num_questions: int = 5

class QuizAnswers(BaseModel):
    answers: dict   # {"Q1": "student answer"}

class FlashRequest(BaseModel):
    subject: str
    num: int = 4

class PathRequest(BaseModel):
    subject: str


# ================================
# HELPER FUNCTION
# ================================
def hf_generate(prompt: str, max_new_tokens: int = 200):
    """
    Call HuggingFace model with a prompt and return text.
    """
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": max_new_tokens}
    }
    try:
        res = requests.post(HF_API_URL, headers=headers, json=payload, timeout=60)
        data = res.json()
        if isinstance(data, list) and "generated_text" in data[0]:
            return data[0]["generated_text"]
        return str(data)
    except Exception as e:
        return f"Error: {e}"


# ================================
# ENDPOINTS
# ================================
@app.get("/")
def root():
    return {"message": "Student AI Assistant backend is running!"}


# ---- 1. General Q&A ----
@app.post("/ask")
def ask_ai(item: Question):
    """
    General AI Q&A (can be used for academics, admin, career, wellbeing).
    """
    answer = hf_generate(item.question, max_new_tokens=200)
    return {"answer": answer}


# ---- 2. Generate Quiz ----
@app.post("/generate-quiz")
def generate_quiz(req: QuizRequest):
    """
    Generate quiz questions for a subject.
    """
    prompt = (
        f"Generate {req.num_questions} exam-style questions for the subject {req.subject}. "
        f"Number them as Q1, Q2, Q3, etc."
    )
    quiz = hf_generate(prompt, max_new_tokens=350)
    return {"quiz": quiz}


# ---- 3. Check Quiz Answers ----
@app.post("/check-quiz")
def check_quiz(item: QuizAnswers):
    """
    Evaluate student answers and return structured JSON (per question + score).
    """
    qa_text = "\n".join([f"{q}: {a}" for q, a in item.answers.items()])

    prompt = f"""
Evaluate the following student answers. 
Return STRICT JSON only, in this format:
{{
  "results": {{
    "Q1": {{"correct": true, "feedback": "short feedback"}},
    "Q2": {{"correct": false, "feedback": "short feedback"}}
  }},
  "score": "X/Y"
}}

Answers:
{qa_text}
"""

    raw_output = hf_generate(prompt, max_new_tokens=400)

    # Try to extract JSON safely
    try:
        json_str = raw_output[raw_output.find("{"):raw_output.rfind("}")+1]
        parsed = json.loads(json_str)
        return parsed
    except Exception:
        return {"error": "Model did not return valid JSON", "raw": raw_output}


# ---- 4. Flashcards ----
@app.post("/flashcards")
def flashcards(req: FlashRequest):
    """
    Generate flashcards for a subject.
    """
    prompt = f"Generate {req.num} flashcards for {req.subject}. Format as Term: Definition."
    text = hf_generate(prompt, max_new_tokens=250)

    cards = []
    for line in text.split("\n"):
        if ":" in line:
            term, definition = line.split(":", 1)
            cards.append({"term": term.strip(), "definition": definition.strip()})

    return {"cards": cards}


# ---- 5. Learning Path ----
@app.post("/path")
def learning_path(req: PathRequest):
    """
    Suggest a step-by-step learning path for a subject.
    """
    prompt = f"Suggest a learning path for {req.subject} in 5 steps. Return as a numbered list."
    text = hf_generate(prompt, max_new_tokens=200)
    steps = [line.strip("0123456789. ") for line in text.split("\n") if line.strip()]
    return {"steps": steps}
