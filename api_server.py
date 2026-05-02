import torch, time
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

ADAPTER_PATH = "/content/drive/MyDrive/lora_adapter_gemma_variant_13_v2"
BASE_MODEL_NAME = "unsloth/gemma-2-2b-it-bnb-4bit"

app = FastAPI(title="NLP Chatbot — ЛР3 Вариант 13")
tokenizer = None
model = None

class ChatRequest(BaseModel):
    message: str
    history: list = []
    max_new_tokens: int = 200
    temperature: float = 0.7

@app.on_event("startup")
async def load_model():
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME,
        quantization_config=bnb_config, device_map="auto")
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    model.eval()
    print("Модель загружена")

@app.get("/", response_class=HTMLResponse)
async def ui():
    with open("static/index.html", encoding="utf-8") as f:
        return f.read()

@app.post("/chat")
async def chat(req: ChatRequest):
    messages = req.history + [{"role": "user", "content": req.message}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs.input_ids.shape[1]
    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(inputs.input_ids, attention_mask=inputs.attention_mask,
            max_new_tokens=req.max_new_tokens, temperature=req.temperature,
            top_k=50, top_p=0.9, do_sample=True, repetition_penalty=1.3,
            pad_token_id=tokenizer.eos_token_id)
    lat = (time.time() - t0) * 1000
    new_tokens = outputs[0][input_len:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return {"response": response, "latency_ms": lat, "tokens_per_sec": len(new_tokens)/(lat/1000)}

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}