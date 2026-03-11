from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

tokenizer = AutoTokenizer.from_pretrained(model_name)

print(model.config)

messages = [
    {"role":"user", "content":"What is the pattern of CBSE class tenth boards exams?"},
    #{"role":"assistant", "content":"Chat templates help LLMs like me to generate more coherent response"},
    #{"role": "user", "content": "How do I use them?"},
]

model_inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(device)
print(model_inputs)

generate_ids = model.generate(**model_inputs, max_new_tokens=128, do_sample=True, temperature=1.0)
#generate_ids = model.generate(**model_inputs)
print(generate_ids)

decode_response = tokenizer.batch_decode(generate_ids, skip_special_tokens=True)

print(decode_response)