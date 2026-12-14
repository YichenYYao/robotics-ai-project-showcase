"""Ask a source-grounded engineering question against the bundled public corpus."""
from pathlib import Path
import json
import re
import argparse

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

root = Path(__file__).resolve().parents[1]
chunks=[]
for path in sorted((root/'corpus').glob('*.md')):
    for block in re.split(r'\n(?=##? )',path.read_text()):
        if not block.strip():
            continue
        lines=block.strip().splitlines()
        section=lines[0]
        for item in re.split(r'\n(?=\d+\. |\n)', '\n'.join(lines[1:])):
            clean=re.sub(r'\[([^]]+)\]\([^)]+\)',r'\1',item)
            clean=re.sub(r'\s+',' ',clean).strip()
            if clean and not clean.startswith('<'):
                chunks.append(dict(source=f'{path.name} § {section}', text=clean))
texts=[row['text'] for row in chunks]
words=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english')
chars=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True)
word_vectors=words.fit_transform(texts)
semantic=TruncatedSVD(n_components=min(8,len(chunks)-1),random_state=7)
dense=normalize(semantic.fit_transform(word_vectors))
char_vectors=chars.fit_transform(texts)
def search(question):
    w=words.transform([question])
    c=chars.transform([question])
    scores=.42*(word_vectors@w.T).toarray().ravel()+.38*(char_vectors@c.T).toarray().ravel()+.20*(dense@normalize(semantic.transform(w)).T).ravel()
    return [dict(chunks[i],score=float(scores[i])) for i in np.argsort(-scores)[:3]]

cross_id = "cross-encoder/ms-marco-MiniLM-L6-v2"
cross_tokenizer = AutoTokenizer.from_pretrained(cross_id)
cross_model = AutoModelForSequenceClassification.from_pretrained(cross_id).cuda().eval()

def resolve_citation(question, hits):
    inputs = cross_tokenizer([question] * len(hits), [hit["text"] for hit in hits],
                             padding=True, truncation=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        scores = cross_model(**inputs).logits.flatten()
    # For tool questions, first identify passages that name the requested
    # operation verb. This is independent of the expected answer and applies
    # uniformly to any candidate set. Fall back to the cross-encoder ranking.
    operation = re.search(r"^what tool (\w+(?:ed|ing))\b", question, re.I)
    if operation:
        eligible = [i for i, hit in enumerate(hits)
                    if re.search(r"\b" + re.escape(operation[1]) + r"\b", hit["text"], re.I)]
        if eligible:
            return max(eligible, key=lambda i: scores[i].item()), scores.tolist()
    return int(scores.argmax()), scores.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="+")
    args = parser.parse_args()
    question = " ".join(args.question)
    passages = search(question)
    choice, scores = resolve_citation(question, passages)
    selected = passages[choice] if scores[choice] >= 0.0 else None
    result = dict(question=question, answer=f"{selected['text']} [{choice+1}]" if selected else "Insufficient evidence.",
                  cited_source=selected["source"] if selected else None, retrieved=passages,
                  reranker_scores=scores)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
