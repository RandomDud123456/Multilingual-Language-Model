from datasets import load_dataset
from transformers import BertTokenizerFast
from tqdm import tqdm

DATASET_NAME = "ai4bharat/sangraha"
DATA_DIR = "verified/eng"
SPLIT = "train"
SEED = 42
BUFFER_SIZE = 10_000
TOKEN_LIMIT = 2_000_000_000
OUTPUT_FILE = "english_raw.txt"
MAX_SEQ_LENGTH = 512

dataset = load_dataset(DATASET_NAME, data_dir=DATA_DIR, split=SPLIT, streaming=True)
tokenizer = BertTokenizerFast.from_pretrained("bert-base-multilingual-cased")

# Shuffle dataset with buffer
dataset = dataset.shuffle(seed=SEED, buffer_size=BUFFER_SIZE)

total_tokens = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as out_file, \
     tqdm(total=TOKEN_LIMIT, desc="Collecting tokens", unit="tok") as pbar:

    for sample in dataset:
        text = sample.get("text")
        if not text:
            continue

        # Tokenize the text and count tokens
        tokens = tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH
        )
        token_count = len(tokens)

        # Stop if we reach the token limit
        if total_tokens + token_count > TOKEN_LIMIT:
            break

        # Write the cleaned text to file
        out_file.write(text.strip() + "\n\n")

        total_tokens += token_count
        pbar.update(token_count)

print(f"\n✅ Done. Collected {total_tokens:,} tokens and saved to '{OUTPUT_FILE}'")
