import os
import json
import string
import nltk
from nltk.corpus import wordnet
from tqdm import tqdm

INPUT_FILE_PATH = r"C:\Users\vsai2\Documents\LAMA\english_final\english_train_clean.txt"
OUTPUT_FILE_PATH = "antonym_dataset_english.json"
TARGET_EXAMPLE_COUNT = 12500

PROMPT_TEMPLATES = [
    "Replace '{word}' with its antonym in the sentence: '{sentence}'",
]

try:
    wordnet.synsets('hello')
except LookupError:
    print("WordNet corpus not found. Downloading...")
    nltk.download('wordnet')
    print("Download complete.")


def get_antonyms(word):
    """
    Finds antonyms for a given word using WordNet.
    Returns a list of antonym strings.
    """
    antonyms = set()
    for syn in wordnet.synsets(word.lower()):
        for lemma in syn.lemmas():
            if lemma.antonyms():
                for antonym_lemma in lemma.antonyms():
                    antonyms.add(antonym_lemma.name().replace('_', ' '))
    return list(antonyms)

def generate_dataset():
    """
    Main function to generate and save the dataset.
    """
    if not os.path.exists(INPUT_FILE_PATH):
        print(f"ERROR: Input file not found at {INPUT_FILE_PATH}")
        return

    dataset_examples = []
    
    print(f"Starting dataset generation from: {INPUT_FILE_PATH}")
    print(f"Targeting {TARGET_EXAMPLE_COUNT} examples...")

    with open(INPUT_FILE_PATH, 'r', encoding='utf-8') as f:
        with tqdm(total=TARGET_EXAMPLE_COUNT, desc="Generating Examples") as pbar:
            for sentence in f:
                sentence = sentence.strip()
                if not sentence:
                    continue

                words = sentence.split()
                
                for i, original_word_with_punc in enumerate(words):
                    clean_word = original_word_with_punc.strip(string.punctuation)
                    if not clean_word:
                        continue
                    
                    antonyms = get_antonyms(clean_word)

                    if antonyms:
                        replacement_antonym = antonyms[0]

                        if clean_word.istitle():
                            replacement_antonym = replacement_antonym.capitalize()
                        
                        prefix = original_word_with_punc[:original_word_with_punc.find(clean_word)]
                        suffix = original_word_with_punc[original_word_with_punc.find(clean_word) + len(clean_word):]
                        new_word = prefix + replacement_antonym + suffix

                        output_words = words[:]
                        output_words[i] = new_word
                        output_sentence = " ".join(output_words)

                        for template in PROMPT_TEMPLATES:
                            sentence_for_prompt = sentence.replace('"', "'")
                            instruction = template.format(word=clean_word, sentence=sentence_for_prompt)
                            
                            dataset_examples.append({
                                "instruction": instruction,
                                "output": output_sentence
                            })
                            pbar.update(1)
                            
                            if len(dataset_examples) >= TARGET_EXAMPLE_COUNT:
                                break 
                    
                    if len(dataset_examples) >= TARGET_EXAMPLE_COUNT:
                        break 
                
                if len(dataset_examples) >= TARGET_EXAMPLE_COUNT:
                    break 

    print(f"\nGenerated a total of {len(dataset_examples)} examples.")

    print(f"Saving dataset to {OUTPUT_FILE_PATH}...")
    with open(OUTPUT_FILE_PATH, 'w', encoding='utf-8') as f:
        json.dump(dataset_examples, f, indent=4, ensure_ascii=False)

    print("Done!")


if __name__ == "__main__":
    generate_dataset()