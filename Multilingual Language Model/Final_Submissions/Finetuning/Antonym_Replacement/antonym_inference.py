import os
import torch
from transformers import (
    Qwen3ForCausalLM,
    PreTrainedTokenizerFast,
)

FINETUNED_CHECKPOINT_PATH = "./qwen3-150m-finetuned-antonyms/checkpoint-1400"
TOKENIZER_FILE = r"C:\Users\vsai2\Documents\LAMA\tokenizer_output_bpe\multilingual_bpe_tokenizer.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Loading tokenizer from: {TOKENIZER_FILE}")
if not os.path.exists(TOKENIZER_FILE):
    raise FileNotFoundError(f"Tokenizer file not found at {TOKENIZER_FILE}")
tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_FILE)
tokenizer.add_special_tokens({
    "pad_token": "<pad>",
    "eos_token": "</s>",
    "bos_token": "<s>",
    "unk_token": "<unk>",
})
tokenizer.pad_token = "<pad>"

print(f"Loading fine-tuned model from: {FINETUNED_CHECKPOINT_PATH}")
if not os.path.isdir(FINETUNED_CHECKPOINT_PATH):
     raise FileNotFoundError(f"Checkpoint directory not found at {FINETUNED_CHECKPOINT_PATH}")
model = Qwen3ForCausalLM.from_pretrained(FINETUNED_CHECKPOINT_PATH)
model.to(DEVICE)
model.eval() 

print("\nModel and tokenizer loaded successfully.")

def get_antonym_replacement(instruction: str):
    formatted_prompt = f"{tokenizer.bos_token}[INST] {instruction} [/INST]"

    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(DEVICE)
    
    inputs.pop("token_type_ids", None)
    
    print("Generating response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,  
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,     
            temperature=1.0,
            top_p=1.0,
        )

    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    try:
        model_answer = full_response.split("[/INST]")[1].strip()
    except IndexError:
        model_answer = "Error: Could not parse model response."

    return model_answer

if __name__ == "__main__":
    english_instruction ="Replace 'happy' with its antonym in the sentence: 'The man is happy.'"
    english_output = get_antonym_replacement(english_instruction)
    print(f"Model Output: {english_output}")
    print("-" * 30)

    telugu_instruction = "'అతను సంతోషంగా ఉన్నాడు.' అనే వాక్యంలో 'సంతోషంగా'కి వ్యతిరేకపదం వాడుతూ తిరిగి వ్రాయండి."
    print("\n--- Testing Telugu Prompt ---")
    print(f"Input Instruction: {telugu_instruction}")
    telugu_output = get_antonym_replacement(telugu_instruction)
    print(f"Model Output: {telugu_output}")
    print("-" * 30)

