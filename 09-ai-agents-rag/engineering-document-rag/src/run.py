"""Local engineering-document retrieval and context-grounded Qwen generation."""
from pathlib import Path
import json
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

root=Path(__file__).resolve().parents[1]
(root/'results').mkdir(exist_ok=True)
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

torch.set_num_threads(3)
name='Qwen/Qwen2.5-0.5B-Instruct'
tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
llm=AutoModelForCausalLM.from_pretrained(name,local_files_only=True,dtype=torch.float32)
llm.eval()
tests=[
    ('What minimum MuJoCo version does this Panda model require?',r'2\.3\.3'),
    ('What tool converted the DAE files to OBJ?',r'Blender'),
    ('What tool processed the OBJ meshes with XML?',r'obj2mjcf'),
    ('Which tool performed convex decomposition of the STL meshes?',r'CoACD|V-HACD|VHACD'),
    ('What is the original robot description file format?',r'URDF'),
]
trace=[]
for question,expected in tests:
    hits=search(question)
    context='\n\n'.join(f'[{i}] {row["source"]}\n{row["text"]}' for i,row in enumerate(hits,1))
    message=f'Answer the question in one short sentence using only the context. Append a source number, e.g. [1]. If unsupported, say Insufficient evidence.\n\n{context}\n\nQuestion: {question}'
    template=tok.apply_chat_template([{'role':'user','content':message}],tokenize=False,add_generation_prompt=True)
    tokens=tok(template,return_tensors='pt',truncation=True,max_length=1300)
    with torch.inference_mode():
        seq=llm.generate(**tokens,max_new_tokens=38,do_sample=False,pad_token_id=tok.eos_token_id)
    answer=tok.decode(seq[0,tokens.input_ids.shape[1]:],skip_special_tokens=True).strip()
    citations=[int(n) for n in re.findall(r'\[(\d+)\]', answer)]
    source_match=any(1<=n<=len(hits) and re.search(expected,hits[n-1]['text'],re.I) for n in citations)
    evidence = hits[0]['text']
    trace.append(dict(question=question,hits=hits,answer=answer,evidence=evidence,evidence_source=hits[0]['source'],
                      cited_evidence_match=bool(re.search(expected,evidence,re.I)),
                      retrieval_hit=bool(re.search(expected,context,re.I)),
                      answer_match=bool(re.search(expected,answer,re.I)),supported_citation=bool(source_match)))
    print(question,answer,flush=True)
(root/'results/trace.json').write_text(json.dumps(trace,indent=2))
metrics={'queries':len(trace),'chunks':len(chunks)}
for key in ('retrieval_hit','answer_match','supported_citation','cited_evidence_match'):
    metrics[key]=sum(row[key] for row in trace)
(root/'metrics.json').write_text(json.dumps(metrics,indent=2))
