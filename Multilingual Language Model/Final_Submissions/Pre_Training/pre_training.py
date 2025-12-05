import os
import torch
from datasets import load_dataset, DatasetDict, concatenate_datasets, load_from_disk
from transformers import (
    Qwen3Config,
    Qwen3ForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
)
from itertools import chain
from transformers.trainer_utils import get_last_checkpoint

data_files = {
    "train": {
        "english": r"C:\Users\vsai2\Documents\LAMA\english_final\english_train_clean.txt",
        "maithili": r"C:\Users\vsai2\Documents\LAMA\maithili_final\mai_train.txt",
        "telugu": r"C:\Users\vsai2\Documents\LAMA\telugu_final\telugu_train_clean.txt",
    },
    "validation": {
        "english": r"C:\Users\vsai2\Documents\LAMA\english_final\english_validation_clean.txt",
        "maithili": r"C:\Users\vsai2\Documents\LAMA\maithili_final\mai_val.txt",
        "telugu": r"C:\Users\vsai2\Documents\LAMA\telugu_final\telugu_validation_clean.txt",
    }
}

TOKENIZER_FILE = r"C:\Users\vsai2\Documents\LAMA\tokenizer_output_bpe\multilingual_bpe_tokenizer.json"
MODEL_OUTPUT_DIR = "./qwen3-150m-multilingual-checkpoints"
LOGGING_DIR = "./qwen3-150m-logs"
BLOCK_SIZE = 1024
PROCESSED_DATA_DIR = "./processed_datasets_cache"

TRAINING_ARGS = {
    "output_dir": MODEL_OUTPUT_DIR,
    "do_eval": True,
    "eval_strategy": "steps",
    "eval_steps": 1000,              
    "logging_steps": 50,            
    "save_strategy": "steps",
    "save_steps": 1000,              
    "save_total_limit": 3,
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "num_train_epochs": 1,
    "per_device_train_batch_size": 2,   
    "per_device_eval_batch_size": 2,
    "gradient_accumulation_steps": 32, 
    "learning_rate": 1e-4,              
    "weight_decay": 0.01,
    "warmup_steps": 5000,              
    "lr_scheduler_type": "cosine",
    "bf16": torch.cuda.is_bf16_supported(),
    "fp16": not torch.cuda.is_bf16_supported(),
    "tf32": True,
    "gradient_checkpointing": True,
    "report_to": "tensorboard",
    "logging_dir": LOGGING_DIR,
}

def load_custom_tokenizer(tokenizer_path):
    print(f"Loading tokenizer from: {tokenizer_path}")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer file not found at {tokenizer_path}.")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)

    tokenizer.add_special_tokens({
        "pad_token": "<pad>",
        "eos_token": "</s>",
        "bos_token": "<s>",
        "unk_token": "<unk>",
    })
    print(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}")
    return tokenizer

def load_and_process_datasets(data_files, tokenizer):
    print("Loading datasets by language...")

    lang_tokens = {"english": "<en>", "maithili": "<mai>", "telugu": "<te>"}
    final_splits = {"train": [], "validation": []}
    
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    print(f"Processed data cache is located at: {PROCESSED_DATA_DIR}")

    def group_texts(examples):
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        if total_length >= BLOCK_SIZE:
            total_length = (total_length // BLOCK_SIZE) * BLOCK_SIZE
        result = {
            k: [t[i : i + BLOCK_SIZE] for i in range(0, total_length, BLOCK_SIZE)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    for split, languages in data_files.items():
        for lang, file_path in languages.items():
            
            save_path = os.path.join(PROCESSED_DATA_DIR, f"{split}_{lang}_grouped")
            
            if os.path.exists(save_path):
                print(f"⏩ Found cached data for {lang} ({split}). Loading from disk.")
                grouped_lang_dataset = load_from_disk(save_path)
                final_splits[split].append(grouped_lang_dataset)
                continue 

            print(f"Processing {lang} {split} data from {file_path}...")

            lang_dataset = load_dataset("text", data_files=file_path, split="train")
            lang_token = lang_tokens[lang]

            def tokenize_function(examples):
                formatted_lines = [
                    f"{lang_token} {line.strip()} {tokenizer.eos_token}"
                    for line in examples["text"] if line.strip()
                ]
                return tokenizer(formatted_lines)

            tokenized_lang_dataset = lang_dataset.map(
                tokenize_function, batched=True, remove_columns=["text"]
            )

            grouped_lang_dataset = tokenized_lang_dataset.map(
                group_texts, batched=True
            )
            
            print(f"✅ Saving processed data for {lang} ({split}) to {save_path}")
            grouped_lang_dataset.save_to_disk(save_path)
            
            final_splits[split].append(grouped_lang_dataset)

    print("\nCombining pre-processed blocks from all languages...")
    train_dataset = concatenate_datasets(final_splits["train"]).shuffle(seed=42)
    validation_dataset = concatenate_datasets(final_splits["validation"])

    lm_datasets = DatasetDict({
        "train": train_dataset,
        "validation": validation_dataset
    })

    print(f"Final processed datasets: {lm_datasets}")
    return lm_datasets

tokenizer = load_custom_tokenizer(TOKENIZER_FILE)

print("\nCreating Qwen3 model configuration...")
config = Qwen3Config(
    vocab_size=tokenizer.vocab_size,
    hidden_size=768,
    intermediate_size=2048,
    num_hidden_layers=12,
    num_attention_heads=12,
    num_key_value_heads=12,
    max_position_embeddings=BLOCK_SIZE * 2,
    pad_token_id=tokenizer.pad_token_id,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    tie_word_embeddings=True,
)

print("Instantiating model...")
model = Qwen3ForCausalLM(config)

print(f"Model created with {model.num_parameters() / 1_000_000:.2f}M parameters.")

lm_datasets = load_and_process_datasets(data_files, tokenizer)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

print("\nInitializing Trainer...")
training_args = TrainingArguments(**TRAINING_ARGS)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=lm_datasets["train"],
    eval_dataset=lm_datasets["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

print("Starting model training...")
# 'resume_from_checkpoint=True' will automatically find the latest model checkpoint
last_checkpoint = get_last_checkpoint(TRAINING_ARGS["output_dir"])
if last_checkpoint:
    print(f"✅ Resuming training from checkpoint: {last_checkpoint}")
else:
    print("🚀 Starting a new training run.")

train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
