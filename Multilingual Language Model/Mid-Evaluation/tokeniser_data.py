import random
from tqdm import tqdm
from transformers import BertTokenizerFast, logging as hf_logging

# ------- Config -------
MAI_FILE = "mai_train.txt"
TELUGU_FILE = "telugu_train.txt"
ENGLISH_FILE = "english_train.txt"
FINAL_FILE = "final.txt"

TELUGU_TOKEN_LIMIT = 50_000_000
ENGLISH_TOKEN_LIMIT = 50_000_000

SEED = 42
random.seed(SEED)

# suppress HF tokenizer warnings (optional)
hf_logging.set_verbosity_error()

tokenizer = BertTokenizerFast.from_pretrained("bert-base-multilingual-cased")
tokenizer.model_max_length = int(1e12)

def load_all_sentences(file_path):
    """Load all non-empty lines from file (keeps order)."""
    sents = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Loading {file_path}", unit="lines"):
            s = line.strip()
            if s:
                sents.append(s)
    return sents

def load_with_token_limit(file_path, max_tokens, tokenizer):
    """
    Read file line-by-line, count tokens with tokenizer.tokenize(), and stop when
    token budget max_tokens is reached (do not include a sentence that would
    exceed the budget).
    """
    sents = []
    token_count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Reading {file_path}", unit="lines"):
            s = line.strip()
            if not s:
                continue
            n_tokens = len(tokenizer.tokenize(s))   # wordpiece count
            if token_count + n_tokens > max_tokens:
                break
            sents.append(s)
            token_count += n_tokens
    print(f"Loaded {len(sents):,} sentences from {file_path} — tokens: {token_count:,}/{max_tokens:,}")
    return sents

def build_final():
    # 1) Load all Maithili sentences (no token limit)
    mai_sentences = load_all_sentences(MAI_FILE)
    print(f"Loaded {len(mai_sentences):,} Maithili sentences.\n")

    # 2) Load Telugu up to token limit
    telugu_sentences = load_with_token_limit(TELUGU_FILE, TELUGU_TOKEN_LIMIT, tokenizer)

    # 3) Load English up to token limit
    english_sentences = load_with_token_limit(ENGLISH_FILE, ENGLISH_TOKEN_LIMIT, tokenizer)

    # 4) Combine and shuffle
    all_sentences = []
    all_sentences.extend(mai_sentences)
    all_sentences.extend(telugu_sentences)
    all_sentences.extend(english_sentences)

    print(f"\nTotal sentences before shuffle: {len(all_sentences):,}")
    random.shuffle(all_sentences)

    # 5) Write final file
    with open(FINAL_FILE, "w", encoding="utf-8") as out:
        for s in tqdm(all_sentences, desc="Writing final file", unit="lines"):
            out.write(s + "\n")

    print(f"\nWrote {len(all_sentences):,} sentences to {FINAL_FILE}.")

build_final()
