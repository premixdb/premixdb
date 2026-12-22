# Fields

```python
query = snapshot.query(
    steps=[
        p.where(p.language.en >= 0.75),
        p.where(p.quality.educational_value >= 1.0),
        p.where(p.topic.label == p.Topic.SCIENCE_AND_TECH),
    ]
)
query.preview()
query.profile()
```

Fields compute on demand when a query runs, persist as flat binary mmap'd columns (`PMXCOL1`), and reuse cached columns immediately when filter thresholds change.

* **Intrinsic and text-statistic fields** (`text.*`, `object.uri`, `source.corpus_id`, and all 16 `datatrove.*` text/word statistics) run **natively in Rust** (`premixdb-core`) with zero Python ML dependencies.
* **Neural and language-ID fields** (`quality.*`, `topic.*`, `content_type.*`, `language.*`, `embedding.harrier`) run through optional Python batch providers (`pip install premixdb[torch,models]` or `uv sync --locked --all-extras`). You can also pass a custom `enrichment=` callback to `PremixDB(...)`.

The built-in shell demo ships with precomputed quality scores and topic logits. Matching demo text reuses these values across machines and query thresholds without model downloads or inference. See the [fixture notes](../src/premixdb/data/demo-enrichment.md) for provenance and regeneration.

| Field | Value | Execution |
| --- | --- | --- |
| `text.bytes`, `text.characters` | Text size | Native Rust (mmap metadata) |
| `datatrove.n_words`, `datatrove.*` | 16 word/line/symbol text statistics | Native Rust (`unicode-segmentation` + `rayon`) |
| `language.en`, `language.label` | Language probability and label | Optional Python (`premixdb[models]` / fastText) |
| `quality.educational_value`, `quality.*` | Regression scores (`QuRating`) | Optional Python (`premixdb[torch,models]`) |
| `topic.label`, `topic.science_and_tech` | Topic label and softmax probability (`WebOrganizer`) | Optional Python (`premixdb[torch,models]`) |
| `content_type.label` | Content-type label (`WebOrganizer`) | Optional Python (`premixdb[torch,models]`) |
| `embedding.harrier` | Normalized document vector (`Harrier`) | Optional Python (`premixdb[torch,models]`) |

Quality scores aren't probabilities. Word counts aren't tokenizer counts.

Built-in field semantics follow [DataTrove](https://github.com/huggingface/datatrove) (reimplemented natively in Rust), [QuRating](https://github.com/princeton-nlp/QuRating), [WebOrganizer](https://github.com/CodeCreator/WebOrganizer), and [Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b).
See [curation](curation.md) for similarity dedupe and mixture domains.
