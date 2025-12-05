import os
import re
import hashlib
import nltk
from collections import OrderedDict
from tqdm import tqdm

INPUT_FILE = "telugu_raw.txt"
TRAIN_FILE = "telugu_train.txt"
VALID_FILE = "telugu_val.txt"
TEST_FILE  = "telugu_test.txt"

SHARD_BITS = 9
NUM_SHARDS = 1 << SHARD_BITS
SHARD_DIR = "shards_telugu"
MAX_OPEN_WRITERS = 128

def clean_line(line: str) -> str:
    """Normalize whitespace and strip."""
    return re.sub(r"\s+", " ", line).strip()

_SENT_SPLIT_RE = re.compile(r"(?<=[\.\?\!।॥…])\s+")

def sentence_iter(line: str):
    """Split line into sentences using Telugu-friendly punctuation or fallback to NLTK."""
    parts = _SENT_SPLIT_RE.split(line.strip())
    if len(parts) > 1:
        for s in parts:
            s = s.strip()
            if s: yield s
    else:
        try:
            for s in nltk.sent_tokenize(line):
                s = s.strip()
                if s: yield s
        except Exception:
            s = line.strip()
            if s: yield s

_LATIN = re.compile(r"[A-Za-z]")

def contains_english(sentence: str) -> bool:
    """Return True if sentence contains any Latin letters (English)."""
    return bool(_LATIN.search(sentence))

def fingerprint(sentence: str) -> str:
    """Normalize sentence for deduplication."""
    return "".join(ch.lower() for ch in sentence if ch.isalnum())

def hash64_bytes(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()

def hash64_int_from_bytes(h8: bytes) -> int:
    return int.from_bytes(h8, "big", signed=False)

def shard_id_from_hash64(val: int) -> int:
    return val & (NUM_SHARDS - 1)

def split_bucket_from_hash64(val: int) -> str:
    r = val / 2**64
    if r < 0.80: return "train"
    if r < 0.90: return "valid"
    return "test"

class ShardWritersLRU:
    """LRU cache for shard file handles to limit open files."""
    def __init__(self, dir_path, max_open):
        self.dir = dir_path
        self.max_open = max_open
        self._open = OrderedDict()

    def write(self, shard_id: int, fp: str, sent: str):
        fh = self._get_writer(shard_id)
        safe_sent = sent.replace("\n", " ").replace("\t", " ")
        fh.write(f"{fp}\t{safe_sent}\n")

    def _get_writer(self, shard_id: int):
        if shard_id in self._open:
            fh = self._open.pop(shard_id)
            self._open[shard_id] = fh
            return fh
        path = os.path.join(self.dir, f"shard_{shard_id:04d}.tsv")
        fh = open(path, "a", encoding="utf-8")
        self._open[shard_id] = fh
        if len(self._open) > self.max_open:
            old_sid, old_fh = self._open.popitem(last=False)
            old_fh.close()
        return fh

    def close_all(self):
        for fh in self._open.values(): fh.close()
        self._open.clear()

def shard_corpus(input_file: str, shard_dir: str):
    os.makedirs(shard_dir, exist_ok=True)
    writers = ShardWritersLRU(shard_dir, MAX_OPEN_WRITERS)

    lines_read = sents_emitted = empty_fp = dropped_english = 0
    file_size = os.path.getsize(input_file)

    with open(input_file, "r", encoding="utf-8", errors="ignore") as fin, \
         tqdm(total=file_size, unit="B", unit_scale=True, desc="Phase 1: Sharding") as pbar:

        for raw_line in fin:
            lines_read += 1
            line = clean_line(raw_line)
            if line:
                for sent in sentence_iter(line):
                    if contains_english(sent):
                        dropped_english += 1
                        continue

                    sents_emitted += 1
                    fp = fingerprint(sent)
                    if not fp:
                        empty_fp += 1
                        continue
                    h64 = hash64_int_from_bytes(hash64_bytes(fp))
                    sid = shard_id_from_hash64(h64)
                    writers.write(sid, fp, sent)
            pbar.update(len(raw_line.encode("utf-8", errors="ignore")))

    writers.close_all()
    print(f"Phase 1 done. Lines: {lines_read:,}, sentences (no English): {sents_emitted:,}, "
          f"empty fingerprints: {empty_fp:,}, dropped due to English: {dropped_english:,}")
    print(f"Shards saved at: {shard_dir}")
    return shard_dir

def dedup_and_split(shard_dir: str, train_file: str, valid_file: str, test_file: str):
    outs = {
        "train": open(train_file, "w", encoding="utf-8"),
        "valid": open(valid_file, "w", encoding="utf-8"),
        "test":  open(test_file,  "w", encoding="utf-8")
    }

    def write_final(sent, bucket): outs[bucket].write(sent + "\n")

    kept = dupes = 0
    stats_splits = {"train": 0, "valid": 0, "test": 0}

    shard_files = sorted(f for f in os.listdir(shard_dir) if f.startswith("shard_") and f.endswith(".tsv"))

    for idx, fname in enumerate(shard_files, 1):
        path = os.path.join(shard_dir, fname)
        seen_fp = set()
        with open(path, "r", encoding="utf-8", errors="ignore") as sf, \
             tqdm(desc=f"Phase 2: Dedup {fname} ({idx}/{len(shard_files)})", unit="rec") as pbar:

            for line in sf:
                if not line: continue
                try: fp, sent = line.rstrip("\n").split("\t", 1)
                except ValueError: continue

                if fp in seen_fp:
                    dupes += 1
                    continue
                seen_fp.add(fp)
                bucket = split_bucket_from_hash64(hash64_int_from_bytes(hash64_bytes(fp)))
                write_final(sent, bucket)
                stats_splits[bucket] += 1
                kept += 1
                pbar.update(1)

        del seen_fp
        try: os.remove(path)
        except OSError: pass

    for f in outs.values(): f.close()
    print("\n--- Summary ---")
    print(f"Kept (unique)       : {kept:,}")
    print(f"  - Train           : {stats_splits['train']:,}")
    print(f"  - Validation      : {stats_splits['valid']:,}")
    print(f"  - Test            : {stats_splits['test']:,}")
    print(f"Duplicates skipped  : {dupes:,}")
    print(f"\n✅ Outputs: {train_file}, {valid_file}, {test_file}")
    print(f"🧹 You can delete shard folder: {shard_dir}")

if __name__ == "__main__":
    try: nltk.data.find("tokenizers/punkt")
    except LookupError:
        print("Downloading 'punkt' tokenizer...")
        nltk.download("punkt")

    if not os.path.exists(INPUT_FILE):
        raise SystemExit(f"❌ Input file not found: {INPUT_FILE}")

    shard_dir = shard_corpus(INPUT_FILE, SHARD_DIR)
    dedup_and_split(shard_dir, TRAIN_FILE, VALID_FILE, TEST_FILE)
