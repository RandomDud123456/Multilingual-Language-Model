from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.normalizers import Sequence, NFD
import logging
import json
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_multilingual_tokenizer():
    """
    Trains a multilingual Byte-Level BPE tokenizer on English, Telugu, and Maithili data
    from a single combined corpus file.
    """
    
    # --- 1. Define file paths and configuration ---
    base_dir = Path(".")
    training_file = base_dir / "final.txt"
    
    vocab_size = 32000
    model_output_dir = Path("tokenizer_output_bpe")
    model_output_dir.mkdir(exist_ok=True)
    
    # --- 2. Initialize tokenizer ---
    logger.info("Initializing Byte-Level BPE tokenizer...")
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.normalizer = Sequence([NFD()])
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tokenizer.decoder = ByteLevelDecoder()
    
    # --- 3. Prepare training data iterator ---
    def get_training_corpus():
        if not os.path.exists(training_file):
            raise FileNotFoundError(f"Training file not found: {training_file}")
        logger.info(f"Reading training data from: {training_file}")
        with open(training_file, 'r', encoding='utf-8') as f:
            for line in f:
                yield line.strip()

    # --- 4. Set up trainer ---
    special_tokens = [
        "<unk>", "<pad>", "<s>", "</s>", 
        "<en>", "<te>", "<mai>", # Language tokens
        "<mask>",                    
    ]
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
    )
    
    # --- 5. Train the tokenizer ---
    logger.info(f"Starting tokenizer training with vocab size {vocab_size}...")
    corpus_iterator = get_training_corpus()
    tokenizer.train_from_iterator(iterator=corpus_iterator, trainer=trainer)
    logger.info("Training completed successfully!")
    
    # --- 6. Save the tokenizer ---
    model_path = model_output_dir / "multilingual_bpe_tokenizer.json"
    tokenizer.save(str(model_path))
    logger.info(f"Tokenizer saved to: {model_path}")
    
    # --- 7. Save vocabulary ---
    vocab_path = model_output_dir / "vocabulary.txt"
    vocab = tokenizer.get_vocab()
    with open(vocab_path, 'w', encoding='utf-8') as f:
        for token, token_id in sorted(vocab.items(), key=lambda x: x[1]):
            f.write(f"{token_id}\t{token}\n")
    logger.info(f"Vocabulary saved to: {vocab_path}")
    
    # --- 8. Save training configuration ---
    config = {
        "vocab_size": vocab_size,
        "model_type": "ByteLevelBPE",
        "special_tokens": special_tokens,
        "languages": ["english", "telugu", "maithili"],
        "data_source": str(training_file),
        "normalization": "NFD",
        "pre_tokenizer": "ByteLevel",
        "decoder": "ByteLevel"
    }
    config_path = model_output_dir / "config.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    logger.info(f"Configuration saved to: {config_path}")
    
    return tokenizer

if __name__ == "__main__":
    tokenizer_path = Path("tokenizer_output") / "multilingual_tokenizer.json"
    if tokenizer_path.exists():
        logger.info(f"Loading existing tokenizer from {tokenizer_path}...")
        trained_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    else:
        logger.info("No existing tokenizer found. Starting training process...")
        trained_tokenizer = train_multilingual_tokenizer()
