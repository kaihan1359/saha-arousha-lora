# ============================================================
#  LoRA fine-tuning, complete code | Saha Arousha Academy
#  Runs on free Google Colab (T4 GPU) or CPU (slower)
# ============================================================

# ---------- Step 0: install (in Colab, run this line in its own cell) ----------
# !pip install -q transformers peft datasets accelerate

import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, PeftModel, get_peft_model

# ---------- Step 1: load a small open model ----------
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# ---------- Step 2: lock the model, add small LoRA "notes" ----------
lora_config = LoraConfig(
    r=8,                      # rank: size of the notes (A and B matrices)
    lora_alpha=16,            # scaling factor for the notes
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],   # attention layers to adapt
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()   # only a tiny % is trainable

# ---------- Step 3: your own question/answer data ----------
# Option A: write examples directly here
examples = [
    {"question": "LoRA چیست؟",
     "answer": "LoRA روشی است که مدل اصلی را قفل می‌کند و فقط دو ماتریس کوچک A و B را آموزش می‌دهد."},
    {"question": "چرا LoRA حافظه‌ی کمی می‌خواهد؟",
     "answer": "چون به‌جای همه‌ی وزن‌ها، فقط درصد کوچکی از پارامترها آموزش می‌بینند."},
    {"question": "خروجی آموزش LoRA چیست؟",
     "answer": "یک فایل کوچک آداپتور که کنار مدل اصلی بارگذاری می‌شود."},
]

# Option B: load from a JSON file: [{"question": "...", "answer": "..."}, ...]
if os.path.exists("my_data.json"):
    with open("my_data.json", encoding="utf-8") as f:
        examples = json.load(f)

MAX_LEN = 256

def build_example(ex):
    messages = [{"role": "user", "content": ex["question"]}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(ex["answer"], add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]

    input_ids = (prompt_ids + answer_ids)[:MAX_LEN]
    # the model learns only the answer; prompt tokens are masked with -100
    labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LEN]
    return {"input_ids": input_ids, "labels": labels}

dataset = Dataset.from_list(examples).map(
    build_example, remove_columns=["question", "answer"]
)

def collate(batch):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attention_mask = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [tokenizer.pad_token_id] * pad)
        labels.append(x["labels"] + [-100] * pad)
        attention_mask.append([1] * len(x["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention_mask),
    }

# ---------- Step 4: train only the notes ----------
args = TrainingArguments(
    output_dir="lora-out",
    num_train_epochs=int(os.environ.get("EPOCHS", 10)),
    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="no",
    fp16=torch.cuda.is_available(),
    report_to="none",
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset,
    data_collator=collate,
)
trainer.train()

# ---------- Step 5: save only the small adapter ----------
model.save_pretrained("my-lora")
tokenizer.save_pretrained("my-lora")
print("Saved adapter files:", os.listdir("my-lora"))

# ---------- Step 6: test the fine-tuned model ----------
def ask(question, m=model):
    messages = [{"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(m.device)
    m.eval()
    with torch.no_grad():
        out = m.generate(**inputs, max_new_tokens=80, do_sample=False)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

print(ask("LoRA چیست؟"))

# ---------- Step 7 (later): reload base model + adapter ----------
base = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
reloaded = PeftModel.from_pretrained(base, "my-lora")

# Optional: merge the notes into the model for faster inference
merged = reloaded.merge_and_unload()
merged.save_pretrained("my-merged-model")
tokenizer.save_pretrained("my-merged-model")
print(ask("LoRA چیست؟", merged))
