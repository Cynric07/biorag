# BioRAG 🧬

**A Retrieval-Augmented Generation (RAG) pipeline for biomedical scientific literature Q&A**

Built with Python · ChromaDB · sentence-transformers · Claude API

---

## What it does

BioRAG lets you ask natural-language questions against a corpus of biomedical research papers and get **grounded, cited answers** — answers that only draw on the documents you provide, not general LLM knowledge.

This project is framed around neuromuscular disease research (Duchenne muscular dystrophy and myotonic dystrophy type 1), mirroring real-world use cases in biotech drug development pipelines where answer traceability to source literature is critical.

---

## Architecture

```
PDF papers
    │
    ▼
PyMuPDF (text extraction)
    │
    ▼
Sliding-window chunker (≈400 tokens, 50-token overlap)
    │
    ▼
S-PubMedBert-MS-MARCO (biomedical sentence embeddings, local)
    │
    ▼
ChromaDB (local vector store, cosine similarity index)
    │
    ╔══════════════════════════════╗
    ║   QUERY TIME                 ║
    ╚══════════════════════════════╝
    │
User question
    │
    ▼
S-PubMedBert-MS-MARCO (embed query — same model as ingest)
    │
    ▼
ChromaDB (retrieve top-k chunks by cosine similarity)
    │
    ▼
Structured prompt builder (system prompt + context injection)
    │
    ▼
Claude API (claude-sonnet-4-20250514)
    │
    ▼
Grounded answer with inline citations → Markdown or JSON output
```

**Key design decisions:**

- **Biomedical embedding model**: `pritamdeka/S-PubMedBert-MS-MARCO` is fine-tuned on PubMed abstracts + MS MARCO, outperforming general models on domain-specific retrieval
- **No cloud infrastructure**: ChromaDB persists to a local SQLite-backed directory
- **Strict grounding**: The system prompt explicitly forbids Claude from using knowledge outside the provided document chunks
- **Structured citation format**: Every claim in the output maps to a `[Source N]` that resolves to a paper title and chunk index
- **JSON output mode**: Enables downstream pipeline integration and automated evaluation

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/biorag.git
cd biorag

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Set your Anthropic API key

```bash
cp .env.example .env
# Edit .env and paste your key:
# ANTHROPIC_API_KEY=sk-ant-...

export ANTHROPIC_API_KEY=$(grep ANTHROPIC_API_KEY .env | cut -d= -f2)
```

### 3. Add research papers

Download 10–15 open-access PDFs from [PubMed Central](https://www.ncbi.nlm.nih.gov/pmc/):

```
Suggested searches:
  - "Duchenne muscular dystrophy exon skipping clinical trial"
  - "myotonic dystrophy DMPK splice regulation"
  - "dystrophin restoration antisense oligonucleotide"
```

Place PDFs in `data/papers/`.

### 4. Ingest the papers

```bash
python src/cli.py ingest --papers_dir data/papers
```

This runs once. Re-run with `--force` to re-index after adding new papers.

### 5. Ask questions

```bash
# Markdown output (default)
python src/cli.py ask "What exon-skipping strategies have shown efficacy in DMD clinical trials?"

# Show which chunks were retrieved
python src/cli.py ask "What is the role of DMPK in DM1 pathogenesis?" --show_chunks

# JSON output for pipeline integration
python src/cli.py ask "Summarise dystrophin restoration approaches" --format json

# Retrieve more context
python src/cli.py ask "What biomarkers are used to evaluate DMD therapy response?" --top_k 8
```

---

## Example output

**Query:** *What exon-skipping strategies have shown efficacy in DMD clinical trials?*

---

### Summary

Exon 51 skipping using phosphorodiamidate morpholino oligomers (PMOs) has shown the most clinical advancement in DMD, with eteplirsen (Sarepta) demonstrating dystrophin restoration in a subset of amenable patients [Source 1]. Casimersen and golodirsen target exons 45 and 53 respectively, and have received FDA accelerated approval based on dystrophin production endpoints [Source 2]. Systemic delivery remains a key challenge, as muscle penetration of naked PMOs is limited [Source 3].

### Key Findings

- Eteplirsen (exon 51 skip) showed ~1% dystrophin restoration above baseline in a 36-week trial, sufficient for FDA accelerated approval [Source 1]
- PMO chemistry is preferred over 2'-OMe phosphorothioate due to improved safety profile and reduced off-target binding [Source 2]
- A cocktail approach targeting multiple exons simultaneously is under investigation for broader patient applicability [Source 3]
- Serum creatine kinase levels and the 6-minute walk test are the primary functional endpoints used across trials [Source 4]

### Limitations & Gaps

The provided documents do not cover gene editing approaches (CRISPR-Cas9 exon deletion) or cell therapy strategies. Trial sizes are small (n=12–51) limiting statistical power. Long-term durability data beyond 3 years is absent from this corpus.

### Sources

1. Cirak et al. 2011 — Exon skipping and dystrophin restoration in DMD — chunk 4
2. Mendell et al. 2016 — Eteplirsen phase 3 results — chunk 7
3. Yokota et al. 2012 — PMO delivery mechanisms — chunk 2
4. McDonald et al. 2013 — Functional outcome measures in DMD — chunk 9

---

## Project structure

```
biorag/
├── data/
│   └── papers/          ← place your PDF corpus here
├── chroma_db/           ← auto-created on first ingest (gitignored)
├── src/
│   ├── ingest.py        ← PDF → chunks → embeddings → ChromaDB
│   ├── retriever.py     ← query embedding + cosine similarity search
│   ├── prompt.py        ← structured prompt builder with context injection
│   ├── answer.py        ← Claude API call + output formatting
│   └── cli.py           ← CLI entry point (ingest / ask subcommands)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Stack

| Component | Tool | Notes |
|---|---|---|
| PDF parsing | PyMuPDF | Handles multi-column academic layouts |
| Embeddings | sentence-transformers | Runs locally, no API cost |
| Embedding model | S-PubMedBert-MS-MARCO | Fine-tuned on PubMed + MARCO |
| Vector store | ChromaDB | Local, SQLite-backed, no cloud setup |
| LLM | Claude (claude-sonnet-4-20250514) | Structured citation output |
| CLI | Click + Rich | Subcommands, pretty terminal output |

---

## Relevance to biotech RAG pipelines

This project directly mirrors the architecture used in scientific document generation and evaluation pipelines at biotech companies working in rare disease drug development:

- **Strict document grounding** prevents hallucinated citations — critical when outputs feed into regulatory documents or medical writing workflows
- **JSON output mode** enables integration with automated evaluation frameworks (e.g., scoring answer faithfulness to source chunks)
- **Domain-specific embeddings** improve retrieval precision on technical scientific language compared to general-purpose models
- **Structured output format** (Summary / Key Findings / Limitations / Sources) aligns with how scientific evidence is presented in clinical development documents

---

## Extending BioRAG

Ideas for further development:

- **Evaluation harness**: Score retrieval recall and answer faithfulness using a held-out Q&A set
- **Hybrid search**: Combine BM25 keyword search with vector similarity (reciprocal rank fusion)
- **Multi-modal**: Extract and embed figure captions separately from body text
- **Web UI**: Wrap the pipeline in a Streamlit or Gradio interface
- **Batch mode**: Process a list of questions and output a structured JSON report

---

## License

MIT
