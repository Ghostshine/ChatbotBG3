from fastapi import FastAPI
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)
from fastapi.middleware.cors import (
    CORSMiddleware
)
import torch
from rag import search_similar

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

MODEL_NAME = (
    "Qwen/Qwen2.5-1.5B-Instruct"
)

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

tokenizer = (
    AutoTokenizer.from_pretrained(
        MODEL_NAME
    )
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="cuda",
)
model.eval()


class ChatRequest(BaseModel):
    prompt: str


@app.post("/chat")
def chat(req: ChatRequest):

    context_docs = search_similar(req.prompt, top_k=3)

    context_text = "\n\n".join(context_docs)

    messages = [
        {
            "role": "system",
            "content": (
                "Jesteś asystentem RAG. "
                "Odpowiadasz tylko na podstawie kontekstu. "
                "Jeśli brak informacji → powiedz: 'Nie ma tego w dokumentach.'"
                "Jeśli nie ma informacji w kontekście, NIE zgaduj."
            )
        },
        {
            "role": "user",
            "content": f"KONTEKST:\n{context_text}\n\nPYTANIE:\n{req.prompt}"
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            top_p=0.8,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[-1]:],
        skip_special_tokens=True
    ).strip()

    return {
        "answer": response,
        "retrieved_docs": len(context_docs),
        "context": context_docs
    }

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "serve:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )