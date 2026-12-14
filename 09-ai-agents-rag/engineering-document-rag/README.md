# Engineering Document RAG

The saved run shows 5/5 Top-3 retrieval hits, 3/5 generated-answer matches, 0/5 supported generated inline citations and 4/5 matching independently displayed first results. Baseline and refined traces are preserved.

## Method

Word and character TF-IDF plus a truncated SVD projection rank passages. Qwen sees the top three labeled chunks and produces a short answer. A regex tests expected answer content and separately tests citations emitted by the model. The demo is an edited slideshow of the saved trace.

## Limitations

Five curated prompts. A separately displayed first result is evidence provenance and does not certify that the generated answer quoted or cited it.

## Artifacts

- [Demo](media/demo.mp4)
- [Metrics](metrics.json)
- [Raw result](results/trace.json)
- [Reproduction](reproduction.md)
- [Technical notes in Chinese](technical-notes.md)
- [Sources](sources.md)

## Screenshot captions

- [01-query](media/screenshots/01-query.png) · Query 1 shows the answer and top retrieved evidence from the saved trace.
- [02-query](media/screenshots/02-query.png) · Query 2 shows the answer and top retrieved evidence from the saved trace.
- [03-query](media/screenshots/03-query.png) · Query 3 shows the answer and top retrieved evidence from the saved trace.
- [04-query](media/screenshots/04-query.png) · Query 4 shows the answer and top retrieved evidence from the saved trace.
- [05-query](media/screenshots/05-query.png) · Query 5 shows the answer and top retrieved evidence from the saved trace.

## Citation experiments

The original and refined baseline runs are unchanged. [Citation v2](runs/citation-v2/metrics.json) verified one inline citation using an exact-quote check. [Constrained citation choice](runs/citation-choice-v3/metrics.json) measured four supported excerpts. [The expanded local benchmark](runs/citation-grounded-v4/metrics.json) separates answer generation, the displayed first retrieval, verified generated citations, supported selected excerpts and abstentions. Selection can be faithful to the returned passage while choosing evidence that answers a different question.

## Workstation grounded-answer mode

The [GPU run](runs/gmu-reranker-v6/metrics.json) reranks the top three retrieved passages with a MiniLM cross-encoder, then renders an exact source excerpt and its indexed citation. It returned supporting excerpts for 13/13 answerable questions and correctly abstained on 2/2 out-of-scope questions. The newest five prompts had four correct supported excerpts and one correct abstention. A [live CLI query](runs/gmu-reranker-v6/live/answer.json) independently emitted the expected file name with its source index. The [grounded demo](runs/gmu-reranker-v6/media/demo.mp4) replays raw inference outputs as slides.

The parallel free-form Qwen output matched 6/13 expected answers and produced 0 supported inline citations across all 15 outputs. The completed user-facing mode is source-extractive. Free-form cited generation remains an open improvement. Results cover a single corpus and a small evaluation set.
