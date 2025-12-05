import os
import torch
from transformers import (
    Qwen3ForCausalLM,
    PreTrainedTokenizerFast,
    pipeline,
)

FINETUNED_MODEL_PATH = "./qwen3-150m-finetuned-coherence"
TOKENIZER_FILE = r"C:\Users\vsai2\Documents\LAMA\tokenizer_output_bpe\multilingual_bpe_tokenizer.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("CUDA available:", torch.cuda.is_available())
print(f"Using device: {DEVICE}")

print(f"Loading tokenizer from: {TOKENIZER_FILE}")
tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_FILE)
tokenizer.add_special_tokens({
    "pad_token": "<pad>",
    "eos_token": "</s>",
    "bos_token": "<s>",
    "unk_token": "<unk>",
})
tokenizer.pad_token = "<pad>"

print(f"Loading fine-tuned model from: {FINETUNED_MODEL_PATH}")
model = Qwen3ForCausalLM.from_pretrained(FINETUNED_MODEL_PATH)
model.to(DEVICE)
model.eval() 

print("\nModel and tokenizer loaded successfully.")

def get_coherence_rating(prompt_text: str):
    """
    Takes a raw text prompt, formats it for the model, runs inference,
    and returns the cleaned model output.
    """
    formatted_prompt = f"{tokenizer.bos_token}[INST] {prompt_text} [/INST]"

    inputs = tokenizer(formatted_prompt, return_tensors="pt", return_attention_mask=True).to(DEVICE)

    inputs.pop("token_type_ids", None)

    print("Generating response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20, 
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,    
        )

    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    model_answer = full_response.split("[/INST]")[-1].strip()
    
    return model_answer

if __name__ == "__main__":
    english_prompt = "Rate the coherence of 'I ate ice cream. Sun is shining.' on a scale of 1 to 5"
    print(f"Input Prompt: {english_prompt}")
    english_rating = get_coherence_rating(english_prompt)
    print(f"Model Output: {english_rating}")
    print("-" * 30)

    english_prompt = "Rate the coherence of 'Abraham Lincoln was the president of the United States. He ended slavery. He was killed by being shot.' on a scale of 1 to 5"
    print(f"Input Prompt: {english_prompt}")
    english_rating = get_coherence_rating(english_prompt)
    print(f"Model Output: {english_rating}")
    print("-" * 30)

    telugu_prompt = "'నేను ఐస్‌క్రీం తిన్నాను. సూర్యుడు ప్రకాశిస్తున్నాడు.' యొక్క సమన్వయ స్థాయిని 1 నుండి 5 వరకు అంచనా వేయండి"
    print("\n--- Testing Telugu Prompt ---")
    print(f"Input Prompt: {telugu_prompt}")
    telugu_rating = get_coherence_rating(telugu_prompt)
    print(f"Model Output: {telugu_rating}")
    print("-" * 30)

    telugu_prompt = "'మోజార్ట్ వియన్నా నుండి వచ్చిన ఒక సంగీతకారుడు. ఆయన సంగీతం వాయించేవారు. ఆయన చాలా ప్రసిద్ధి పొందారు.' యొక్క సమన్వయ స్థాయిని 1 నుండి 5 వరకు అంచనా వేయండి"
    print("\n--- Testing Telugu Prompt ---")
    print(f"Input Prompt: {telugu_prompt}")
    telugu_rating = get_coherence_rating(telugu_prompt)
    print(f"Model Output: {telugu_rating}")
    print("-" * 30)

