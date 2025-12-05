import random
import json
import csv
import re
from datasets import load_dataset

NUM_EXAMPLES = 12500   
MAX_SENTENCES = 8    
OUTPUT_JSON = "hybrid_coherence_dataset.json"
OUTPUT_CSV  = "hybrid_coherence_dataset.csv"

def clean_wiki_text(text: str) -> str:
    """Remove markup tokens from wiki40b and preserve sentence boundaries."""
    text = re.sub(r"_START_[A-Z]+_", " ", text)   
    text = text.replace("_NEWLINE_", ". ")       
    text = re.sub(r"\s+", " ", text).strip()     
    return text

def split_sentences(text):
    """Very simple sentence splitter based on '.'"""
    return [s.strip() for s in text.split(".") if len(s.strip()) > 3]

def perturb(sentences, coherence_level):
    """
    Apply perturbations depending on desired coherence rating.
    Scale meaning:
    5 = fully coherent
    4 = mostly coherent (small noise)
    3 = somewhat related but with jumps
    2 = weakly related
    1 = random / incoherent
    """
    if coherence_level == 5:
        return " ".join(sentences)
    elif coherence_level == 4:
        insert_idx = random.randint(0, len(sentences))
        sents = sentences[:]
        sents.insert(insert_idx, random.choice(RANDOM_SENTENCES))
        return " ".join(sents)
    elif coherence_level == 3:
        insert_idx = random.randint(0, len(sentences))
        sents = sentences[:]
        random.shuffle(sents)
        sents.insert(insert_idx, random.choice(RANDOM_SENTENCES))
        return " ".join(sents)
    elif coherence_level == 2:
        incoherent = []
        num_keep = min(2, len(sentences))  
        incoherent.extend(random.sample(sentences, num_keep))
        num_random = max(2, len(sentences) - num_keep)  
        incoherent.extend(random.sample(RANDOM_SENTENCES, num_random))
        random.shuffle(incoherent)
        return " ".join(incoherent)
    else:  
        return " ".join(random.sample(RANDOM_SENTENCES, min(len(sentences), 5)))

RANDOM_SENTENCES = [
    "The pizza tastes great.",
    "My laptop is broken.",
    "I like swimming on weekends.",
    "Birds fly in the sky.",
    "The phone rang loudly.",
    "Bananas are yellow.",
    "I bought new shoes yesterday.",
    "The sun is hot in summer.",
    "Ice cream melts quickly.",
    "Cars drive on the road."
]


print("Loading wiki40b dataset...")
wiki = load_dataset("wiki40b", "en", split="train[:1%]")  

dataset = []

for row in wiki:
    text = clean_wiki_text(row["text"])
    sentences = split_sentences(text)

    if len(sentences) < 3:
        continue

    n = random.randint(3, MAX_SENTENCES)
    passage = sentences[:n]

    for coherence_level in range(1, 6):
        variant = perturb(passage, coherence_level)
        example = {
            "prompt": f"Rate the coherence of '{variant}' on a scale of 1 to 5",
            "output": f"The coherence is {coherence_level}"
        }
        dataset.append(example)

    if len(dataset) >= NUM_EXAMPLES:
        break

print(f"Generated {len(dataset)} examples.")

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)

with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["prompt", "output"])
    writer.writeheader()
    for row in dataset:
        writer.writerow(row)

print(f"✅ Saved to {OUTPUT_JSON} and {OUTPUT_CSV}")