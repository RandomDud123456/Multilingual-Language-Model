MODEL_CHECKPOINT_DIR = os.path.join("./qwen3-150m-multilingual-checkpoints", "checkpoint-115888") 
TOKENIZER_FILE = r"C:\Users\vsai2\Documents\LAMA\tokenizer_output_bpe\multilingual_bpe_tokenizer.json"

# INPUT_TEXT = "<te> అతను ఎ" # Telugu: 
# INPUT_TEXT = "He is a"
INPUT_TEXT = "<mai> ओ अछि" 

def run_chained_inference(model_path, tokenizer_path, prompt, min_total_tokens=256):
    """
    Generates text iteratively, where each completed sentence (ending in </s>)
    becomes the prompt for the next, until a minimum total token count is reached.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")

    print(f"🔄 Loading model from: {model_path}")
    model = Qwen3ForCausalLM.from_pretrained(model_path)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    model.to(device)
    model.eval()

    print(f"\n➡️  Initial Prompt: '{prompt}'")
    generated_tokens = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    print(f"\n⏳ Starting chained generation loop until at least {min_total_tokens} tokens...")
    iteration = 1
    with torch.no_grad():
        while generated_tokens.shape[1] < min_total_tokens:
            print(f"\n--- Iteration {iteration} (Current tokens: {generated_tokens.shape[1]}) ---")

            input_ids = generated_tokens
            attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)

            output_tokens = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=128, 
                do_sample=True,
                temperature=0.3,
                top_k=50,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id
            )

            generated_tokens = output_tokens
            iteration += 1

    final_text = tokenizer.decode(generated_tokens[0], skip_special_tokens=True)

    print(f"\n🎉 --- Final Chained Output (Total tokens: {generated_tokens.shape[1]}) --- 🎉")
    print(final_text)

if not os.path.exists(MODEL_CHECKPOINT_DIR):
    print(f"❌ Error: Checkpoint directory not found at '{MODEL_CHECKPOINT_DIR}'")
else:
    run_chained_inference(MODEL_CHECKPOINT_DIR, TOKENIZER_FILE, INPUT_TEXT)