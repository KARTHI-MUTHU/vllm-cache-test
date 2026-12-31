"""Build the working corpus from MTS-Dialog (CC BY 4.0). PUBLIC TEXT, NOT PATIENT RECORDS."""
import glob, hashlib, os
import numpy as np, pandas as pd
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load():
    fs = sorted(glob.glob(os.path.join(ROOT, "data", "MTS-Dialog-*.csv")))
    d = pd.concat([pd.read_csv(f, usecols=["section_header", "section_text", "dialogue"]) for f in fs])
    d = d.dropna().drop_duplicates("dialogue")
    d = d[d.section_text.str.split().str.len() >= 8]          # drop stubs such as "None."
    d = d.drop_duplicates("section_text").reset_index(drop=True)
    return d

def build():
    """Return token lists for notes and dialogues, and the query-by-note cosine matrix."""
    d = load()
    tok = Tokenizer(models.BPE(unk_token="[UNK]")); tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    tok.train_from_iterator(list(d.section_text) + list(d.dialogue),
        trainers.BpeTrainer(vocab_size=8000, special_tokens=["[UNK]"], show_progress=False))
    notes = [e.ids for e in tok.encode_batch(list(d.section_text))]
    dial = [e.ids for e in tok.encode_batch(list(d.dialogue))]
    v = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(list(d.section_text) + list(d.dialogue))
    sim = np.asarray((v.transform(d.dialogue) @ v.transform(d.section_text).T).todense(), dtype=np.float64)
    return notes, dial, sim

if __name__ == "__main__":
    n, q, s = build()
    ln, lq = np.array([*map(len, n)]), np.array([*map(len, q)])
    top = -np.sort(-s, axis=1)[:, :6]
    r = dict(records=len(n), note_tokens_mean=ln.mean(), note_tokens_median=np.median(ln),
             dialogue_tokens_mean=lq.mean(), dialogue_tokens_median=np.median(lq),
             own_note_top1_share=(s.argmax(1) == np.arange(len(n))).mean(),
             median_gap_rank5_rank6=np.median(top[:, 4] - top[:, 5]),
             corpus_sha256=hashlib.sha256(repr((n, q)).encode()).hexdigest())
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True); pd.DataFrame(r.items(), columns=["quantity", "value"]).to_csv(os.path.join(ROOT, "results/corpus.csv"), index=False)
    print(r)
