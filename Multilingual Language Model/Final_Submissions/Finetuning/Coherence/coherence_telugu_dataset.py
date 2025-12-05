import random
import json
import csv
import re
import requests
import time
from datasets import load_dataset
from tqdm import tqdm

NUM_EXAMPLES = 12500  
MAX_SENTENCES = 8
OUTPUT_JSON = "hybrid_coherence_dataset_telugu.json"
MT_API_URL = "https://ssmt.iiit.ac.in/onemt"


def run_mt_api(text: str, source: str = "eng", target: str = "tel") -> str:
    """
    Calls the machine translation API to translate text.
    Includes error handling and retries.
    """
    if not text or not text.strip():
        return ""
    out = {"source_language": source, "target_language": target, "text": text, "mode": "versionvMD"}
    headers = {'Content-type': 'application/json', 'Accept': 'text/plain'}
    
    for attempt in range(3): 
        try:
            r = requests.post(MT_API_URL, data=json.dumps(out), headers=headers, timeout=15)
            r.raise_for_status()  
            json_output = r.json()
            return json_output.get('data', '')
        except requests.exceptions.RequestException as e:
            print(f"API Error: {e}. Retrying in {2 ** attempt} seconds...")
            time.sleep(2 ** attempt)
    return ""

def clean_wiki_text(text: str) -> str:
    """Remove markup tokens from wiki40b and preserve sentence boundaries."""
    text = re.sub(r"_START_[A-Z]+_", " ", text)
    text = text.replace("_NEWLINE_", ". ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def split_sentences(text: str):
    """Very simple sentence splitter based on '.'"""
    return [s.strip() for s in text.split(".") if len(s.strip()) > 5]

def perturb_telugu(sentences_telugu, coherence_level, random_sentences_telugu):
    """
    Apply perturbations to a list of TELUGU sentences.
    5=coherent, 4=one random insert, 3=shuffled+insert, 2=mix, 1=random
    """
    num_sentences = len(sentences_telugu)
    if coherence_level == 5:
        return " ".join(sentences_telugu)
    elif coherence_level == 4:
        sents = sentences_telugu[:]
        insert_idx = random.randint(0, num_sentences)
        sents.insert(insert_idx, random.choice(random_sentences_telugu))
        return " ".join(sents)
    elif coherence_level == 3:
        sents = sentences_telugu[:]
        random.shuffle(sents)
        insert_idx = random.randint(0, num_sentences)
        sents.insert(insert_idx, random.choice(random_sentences_telugu))
        return " ".join(sents)
    elif coherence_level == 2:
        num_keep = min(2, num_sentences)
        num_random = max(2, num_sentences - num_keep)
        incoherent = random.sample(sentences_telugu, num_keep)
        incoherent.extend(random.sample(random_sentences_telugu, num_random))
        random.shuffle(incoherent)
        return " ".join(incoherent)
    else:  
        return " ".join(random.sample(random_sentences_telugu, min(num_sentences, 5)))

print("Translating the random sentence pool to Telugu...")
RANDOM_SENTENCES_ENGLISH = [
    "The pizza tastes great.", "My laptop is broken.", "I like swimming on weekends.",
    "Birds fly in the sky.", "The phone rang loudly.", "Bananas are yellow.",
    "I bought new shoes yesterday.", "The sun is hot in summer.", "Ice cream melts quickly.",
    "Cars drive on the road."
]
RANDOM_SENTENCES_TELUGU = [run_mt_api(s) for s in tqdm(RANDOM_SENTENCES_ENGLISH, desc="Translating noise")]
print("Translation of random sentences complete.\n")


print("Loading wiki40b dataset...")
wiki = load_dataset("wiki40b", "en", split="train[:1%]")

print(f"Generating and translating up to {NUM_EXAMPLES} examples...")
dataset = []
pbar = tqdm(total=NUM_EXAMPLES)

for row in wiki:
    text_en = clean_wiki_text(row["text"])
    sentences_en = split_sentences(text_en)

    if len(sentences_en) < 3:
        continue

    n = random.randint(3, MAX_SENTENCES)
    passage_en = sentences_en[:n]

    passage_telugu = [run_mt_api(s) for s in passage_en]
    passage_telugu = [s for s in passage_telugu if s] 
    
    if len(passage_telugu) < 3:
        continue

    for coherence_level in range(1, 6):
        variant_telugu = perturb_telugu(passage_telugu, coherence_level, RANDOM_SENTENCES_TELUGU)
        
        if not variant_telugu:
            continue

        example = {
            "prompt": f"'{variant_telugu}' యొక్క సమన్వయ స్థాయిని 1 నుండి 5 వరకు అంచనా వేయండి",
            "output": f"సమన్వయ స్థాయి {coherence_level} ఉంది"
        }
        dataset.append(example)
        pbar.update(1)

    if len(dataset) >= NUM_EXAMPLES:
        break

pbar.close()

print(f"\nGenerated {len(dataset)} Telugu examples.")

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)

print(f"✅ Saved to {OUTPUT_JSON}")
