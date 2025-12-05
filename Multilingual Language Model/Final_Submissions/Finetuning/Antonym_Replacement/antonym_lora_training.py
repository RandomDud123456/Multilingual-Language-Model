import os
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    Qwen3ForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training, PeftModel

PRETRAINED_CHECKPOINT_PATH = os.path.abspath("./qwen3-150m-multilingual-checkpoints/checkpoint-26000")
TOKENIZER_FILE = r"C:\Users\vsai2\Documents\LAMA\tokenizer_output_bpe\multilingual_bpe_tokenizer.json"

FINETUNE_DATA_FILES = [
    r"C:\Users\vsai2\Documents\LAMA\antonym_dataset_english.json",
    r"C:\Users\vsai2\Documents\LAMA\antonym_dataset_telugu.jsonl",
]

FINETUNE_OUTPUT_DIR = "./qwen3-150m-lora-finetuned-antonyms"
FINETUNE_LOGGING_DIR = "./qwen3-150m-lora-finetune-logs-antonyms"

FINETUNE_ARGS = {
    "output_dir": FINETUNE_OUTPUT_DIR,
    "do_train": True,
    "do_eval": True,
    "eval_strategy": "steps",
    "eval_steps": 200,
    "logging_steps": 20,
    "save_strategy": "steps",
    "save_steps": 200,
    "save_total_limit": 3,
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 8,
    "learning_rate": 2e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.05,
    "lr_scheduler_type": "cosine",
    "bf16": torch.cuda.is_bf16_supported(),
    "fp16": not torch.cuda.is_bf16_supported(),
    "gradient_checkpointing": False,
    "report_to": "tensorboard",
    "logging_dir": FINETUNE_LOGGING_DIR,
    "save_safetensors": True,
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
    tokenizer.pad_token = "<pad>"
    print(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}")
    return tokenizer

def load_and_format_finetune_data(file_paths, tokenizer):
    print("Loading antonym fine-tuning datasets...")
    
    num_examples_per_lang = 25000
    all_datasets = []

    for fp in file_paths:
        print(f"Loading {num_examples_per_lang} examples from {fp}...")
        dataset = load_dataset("json", data_files=fp, split=f"train[:{num_examples_per_lang}]")
        all_datasets.append(dataset)
        
    combined_dataset = concatenate_datasets(all_datasets)
    print(f"Combined dataset has {len(combined_dataset)} examples.")

    def format_instruction(example):
        return {
            "text": f"{tokenizer.bos_token}[INST] {example['instruction']} [/INST] {example['output']}{tokenizer.eos_token}"
        }

    formatted_dataset = combined_dataset.map(format_instruction)
    tokenized_dataset = formatted_dataset.map(
        lambda examples: tokenizer(examples["text"], truncation=True, max_length=512, padding="max_length"),
        batched=True,
        remove_columns=["instruction", "output", "text"]
    )
    
    def add_labels(examples):
        examples["labels"] = examples["input_ids"].copy()
        return examples
        
    final_dataset = tokenized_dataset.map(add_labels, batched=True)
    split_dataset = final_dataset.train_test_split(test_size=0.05, seed=42)
    print(f"Final processed datasets for fine-tuning: {split_dataset}")
    return split_dataset

class PeftTrainer(Trainer):
    """Custom Trainer that saves only the LoRA adapter."""
    
    def save_model(self, output_dir=None, _internal_call=False):
        # Save LoRA adapter instead of full model
        output_dir = output_dir or self.args.output_dir
        print(f"🔹 Saving LoRA adapter to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        return super().compute_loss(model, inputs, return_outputs)

tokenizer = load_custom_tokenizer(TOKENIZER_FILE)
pad_token_id = tokenizer.pad_token_id

print(f"\nLoading base model from pre-trained checkpoint: {PRETRAINED_CHECKPOINT_PATH}")
model = Qwen3ForCausalLM.from_pretrained(
    PRETRAINED_CHECKPOINT_PATH,
    pad_token_id=pad_token_id,
)
print(f"Base model loaded with {model.num_parameters() / 1_000_000:.2f}M parameters.")

model.resize_token_embeddings(len(tokenizer))

model = prepare_model_for_kbit_training(model)

print("\nConfiguring LoRA adapter...")
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none",
)
model = get_peft_model(model, peft_config)
print("\nModel adapted for LoRA fine-tuning.")
model.print_trainable_parameters()

lm_datasets = load_and_format_finetune_data(FINETUNE_DATA_FILES, tokenizer)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

print("\nInitializing Trainer for LoRA fine-tuning...")
training_args = TrainingArguments(**FINETUNE_ARGS)
trainer = PeftTrainer(
    model=model,
    args=training_args,
    train_dataset=lm_datasets["train"],
    eval_dataset=lm_datasets["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("🚀 Starting LoRA fine-tuning on antonym data...")
trainer.train()
print("✅ Fine-tuning complete.")

print(f"\nSaving final LoRA adapter to {FINETUNE_OUTPUT_DIR}")
trainer.save_model(FINETUNE_OUTPUT_DIR)
print("LoRA adapter saved successfully.")
