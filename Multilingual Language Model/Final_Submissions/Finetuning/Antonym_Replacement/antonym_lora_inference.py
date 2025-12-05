import os
import torch
from transformers import Qwen3ForCausalLM, PreTrainedTokenizerFast
from peft import PeftModel

BASE_MODEL_PATH = os.path.abspath(r"C:\Users\vsai2\Documents\LAMA\training\qwen3-150m-multilingual-checkpoints\checkpoint-115888")
TOKENIZER_FILE = r"C:\Users\vsai2\Documents\LAMA\tokenizer_output_bpe\multilingual_bpe_tokenizer.json"
LORA_ADAPTER_PATH = "./qwen3-150m-lora-finetuned-antonyms/checkpoint-4455"  # LoRA adapter checkpoint

tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_FILE)
tokenizer.add_special_tokens({
    "pad_token": "<pad>",
    "eos_token": "</s>",
    "bos_token": "<s>",
    "unk_token": "<unk>",
})
tokenizer.pad_token = "<pad>"

base_model = Qwen3ForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    pad_token_id=tokenizer.pad_token_id,
)

base_model.resize_token_embeddings(len(tokenizer))

model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
model.eval()

prompt = "'అతను సంతోషంగా ఉన్నాడు.' అనే వాక్యంలో 'సంతోషంగా'కి వ్యతిరేకపదం వాడుతూ తిరిగి వ్రాయండి."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

if "token_type_ids" in inputs:
    inputs.pop("token_type_ids")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
print("🔹 Model output:", tokenizer.decode(generated_tokens, skip_special_tokens=True))
