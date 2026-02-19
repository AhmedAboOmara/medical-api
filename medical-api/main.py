from fastapi import FastAPI, File, UploadFile
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import torch
from PIL import Image
import pytesseract
import os
import re

# ================================
# Paths
# ================================
base_model = "Qwen/Qwen2.5-3B-Instruct"
lora_path = "./qwen-medical-lora"

# ================================
# Tokenizer + Model
# ================================
tokenizer = AutoTokenizer.from_pretrained(base_model)
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16
)

model = PeftModel.from_pretrained(model, lora_path)
model.eval()

# ================================
# FastAPI
# ================================
app = FastAPI()

# Keywords for OCR filtering
PATIENT_INFO_KEYWORDS = [r"patient", r"name", r"age", r"sex", r"gender", r"lab", r"clinic", r"doctor", r"dr\.", r"date"]
TEST_KEYWORDS = ["glucose", "hb", "hba1c", "bilirubin", "creatinine", "urea", "crp", "mcv", "mch", "haemoglobin"]

def clean_ocr_line(line):
    line = re.sub(r"(\d),(\d)", r"\1.\2", line)
    return line.strip()

def remove_personal_info(text):
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        lower = line.lower()
        if any(re.search(k, lower) for k in PATIENT_INFO_KEYWORDS):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)

def extract_test_results(text):
    results = []
    lines = text.split("\n")
    for line in lines:
        lower = line.lower()
        if any(k in lower for k in TEST_KEYWORDS):
            if re.search(r"\d", line):
                results.append(clean_ocr_line(line))
    return results

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    img = Image.open(file.file)
    raw_text = pytesseract.image_to_string(img)
    clean_text = remove_personal_info(raw_text)
    tests = extract_test_results(clean_text)

    if not tests:
        return {"tests": [], "diagnosis": "No test results detected"}

    input_text = "\n".join([f"- {t}" for t in tests])
    prompt = f"Instruction: Analyze the following medical test results and determine the patient's condition.\n\nPatient Test Results:\n{input_text}\n\nAnswer:"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.2,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    result = tokenizer.decode(output[0], skip_special_tokens=True)
    return {"tests": tests, "diagnosis": result.replace(prompt, "").strip()}
