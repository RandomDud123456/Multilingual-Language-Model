import os
import json
import string
import nltk
from nltk.corpus import wordnet
from tqdm import tqdm
import requests 

INPUT_FILE_PATH = r"C:\Users\vsai2\Documents\LAMA\telugu_final\telugu_train_clean.txt"
OUTPUT_FILE_PATH = "antonym_dataset_telugu.jsonl"
TARGET_EXAMPLE_COUNT = 12500

PROMPT_TEMPLATES = [
    "'{sentence}' అనే వాక్యంలో '{word}'ని దాని వ్యతిరేకపదంతో భర్తీ చేయండి.",
]

try:
    wordnet.synsets('hello')
except LookupError:
    print("WordNet corpus not found. Downloading...")
    nltk.download('wordnet')
    print("Download complete.")

MT_API_URL = "https://ssmt.iiit.ac.in/onemt"

def run_mt_api_with_arguments(text, source, target):
    """Run MT API. Returns translated text or None if an error occurs."""
    if not text:
        return None
    try:
        out = {"source_language": source, "target_language": target, "text": text, "mode": "versionvMD"}
        headers = {'Content-type': 'application/json', 'Accept': 'text/plain'}
        r = requests.post(MT_API_URL, data=json.dumps(out), headers=headers, timeout=10)
        r.raise_for_status()
        json_output = r.json()
        target_text = json_output.get('data')
        return target_text
    except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
        return None

def get_antonyms(word):
    """Finds antonyms for a given English word using WordNet."""
    antonyms = set()
    for syn in wordnet.synsets(word.lower()):
        for lemma in syn.lemmas():
            if lemma.antonyms():
                for antonym_lemma in lemma.antonyms():
                    antonyms.add(antonym_lemma.name().replace('_', ' '))
    return list(antonyms)

def generate_dataset_telugu():
    """Generates the Telugu antonym dataset, writing each example incrementally."""
    if not os.path.exists(INPUT_FILE_PATH):
        print(f"ERROR: Input file not found at {INPUT_FILE_PATH}")
        return

    start_count = 0
    file_mode = 'w'
    if os.path.exists(OUTPUT_FILE_PATH):
        try:
            with open(OUTPUT_FILE_PATH, 'r', encoding='utf-8') as f:
                start_count = sum(1 for line in f)
            file_mode = 'a' 
            print(f"Resuming. Found {start_count} examples in existing file.")
        except Exception as e:
            print(f"Could not read existing file, starting from scratch. Error: {e}")
            start_count = 0

    if start_count >= TARGET_EXAMPLE_COUNT:
        print("Target example count already reached. Exiting.")
        return

    print(f"Starting Telugu dataset generation from: {INPUT_FILE_PATH}")
    print(f"Targeting {TARGET_EXAMPLE_COUNT} examples... (Writing to {OUTPUT_FILE_PATH})")

    with open(OUTPUT_FILE_PATH, file_mode, encoding='utf-8') as out_file:
        with open(INPUT_FILE_PATH, 'r', encoding='utf-8') as in_file:
            with tqdm(initial=start_count, total=TARGET_EXAMPLE_COUNT, desc="Generating Examples") as pbar:
                for sentence in in_file:
                    sentence = sentence.strip()
                    if not sentence:
                        continue

                    words = sentence.split()
                    
                    for i, original_word_with_punc in enumerate(words):
                        clean_telugu_word = original_word_with_punc.strip(string.punctuation)
                        if not clean_telugu_word:
                            continue
                        
                        english_word = run_mt_api_with_arguments(clean_telugu_word, "tel", "eng")
                        if not english_word:
                            continue

                        english_antonyms = get_antonyms(english_word)
                        if not english_antonyms:
                            continue
                        
                        first_english_antonym = english_antonyms[0]
                        telugu_antonym = run_mt_api_with_arguments(first_english_antonym, "eng", "tel")
                        
                        if not telugu_antonym or telugu_antonym == clean_telugu_word:
                            continue

                        prefix = original_word_with_punc[:original_word_with_punc.find(clean_telugu_word)]
                        suffix = original_word_with_punc[original_word_with_punc.find(clean_telugu_word) + len(clean_telugu_word):]
                        new_word = prefix + telugu_antonym + suffix

                        output_words = words[:]
                        output_words[i] = new_word
                        output_sentence = " ".join(output_words)

                        for template in PROMPT_TEMPLATES:
                            sentence_for_prompt = sentence.replace('"', "'")
                            instruction = template.format(word=clean_telugu_word, sentence=sentence_for_prompt)
                            
                            example = {"instruction": instruction, "output": output_sentence}
                            out_file.write(json.dumps(example, ensure_ascii=False) + '\n')
                            
                            pbar.update(1)
                            
                            if pbar.n >= TARGET_EXAMPLE_COUNT:
                                break
                        
                        if pbar.n >= TARGET_EXAMPLE_COUNT:
                            break
                    
                    if pbar.n >= TARGET_EXAMPLE_COUNT:
                        break
    
    print(f"\nProcess complete. Total examples in file: {pbar.n}")

if __name__ == "__main__":
    generate_dataset_telugu()