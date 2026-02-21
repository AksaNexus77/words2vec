# Word Embeddings (Word2Vec) — API Corpus + Training + Mini Classification

A complete end-to-end NLP project that:

1. **Collects** a real-world corpus via the **Wikipedia REST API** (≥ 100 articles, 4 categories)
2. **Trains** Word2Vec models (CBOW + Skip-gram) with **gensim**
3. **Experiments** with similarity, analogy, and 2-D visualisation (t-SNE & PCA)
4. **Classifies** documents with **Logistic Regression** on averaged embeddings

---

## Project Structure

```
word2vec_project/
├── Word2Vec_Project.ipynb   ← main notebook (all 5 parts)
├── requirements.txt
├── README.md
├── models/                  ← saved Word2Vec models (created at runtime)
│   ├── cbow_model.model
│   └── skipgram_model.model
└── outputs/                 ← plots & CSV results (created at runtime)
    ├── category_distribution.png
    ├── embedding_visualization.png
    ├── confusion_matrix.png
    ├── per_class_metrics.png
    └── similarity_results.csv
```

> `wikipedia_corpus.csv` is generated in the **same directory** as the notebook after running Part A.

---

## Setup & Run

### 1 — Clone and install dependencies

```bash
git clone https://github.com/<your-username>/word2vec-project.git
cd word2vec-project
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — Launch Jupyter

```bash
jupyter notebook Word2Vec_Project.ipynb
```

### 3 — Run all cells top-to-bottom

The notebook is self-contained. The first cell installs packages automatically; subsequent cells:

| Cell block | Action |
|------------|--------|
| Part A | Hits Wikipedia API, saves `wikipedia_corpus.csv` |
| Part B | Preprocesses text, shows before/after examples |
| Part C | Trains CBOW & Skip-gram, saves models |
| Part D | Similarity search, analogies, t-SNE / PCA plot |
| Part E | Averaged doc vectors → LR classifier, confusion matrix |

---

## Parts Overview

### Part A — Dataset (Wikipedia API)

- **Categories**: `education`, `health`, `sports`, `technology`
- **Target**: ≥ 30 articles per category (≥ 120 total)
- Uses `https://en.wikipedia.org/w/api.php` (search) + `https://en.wikipedia.org/api/rest_v1/page/summary/{title}` (fetch)
- Output: `wikipedia_corpus.csv` with columns `title`, `category`, `text`

### Part B — Preprocessing Pipeline

```
raw text
  → lowercase
  → remove punctuation & digits (regex)
  → collapse whitespace
  → word_tokenize (NLTK)
  → remove English stopwords
  → keep tokens with len ≥ 2
```

### Part C — Word2Vec Training

| Setting | Value |
|---------|-------|
| `vector_size` | 100 |
| `window` | 5 |
| `min_count` | 2 |
| `epochs` | 20 |
| `workers` | 4 |
| CBOW `sg` | 0 |
| Skip-gram `sg` | 1 |

### Part D — Embedding Experiments

- **5 keywords**: `teacher`, `hospital`, `football`, `computer`, `research`
- **2 analogy tests** using `model.wv.most_similar(positive=[...], negative=[...])`
- **Visualisation**: t-SNE + PCA side-by-side for 50 words, colour-coded by category

### Part E — Classification

- Document vector = **mean of word vectors** in the document
- **Logistic Regression** (scikit-learn, `max_iter=1000`)
- Reports: accuracy, full `classification_report`, confusion matrix heatmap, per-class bar chart

---

## Expected Results

| Metric | Typical Range |
|--------|---------------|
| Vocabulary size | 800 – 2 000 |
| CBOW accuracy | 70 – 90 % |
| Skip-gram accuracy | 72 – 92 % |

Results vary based on Wikipedia API responses at runtime.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `KeyError` in analogy test | The word isn't in the vocabulary — check spelling or lower `min_count` |
| Low accuracy | Increase `TARGET_PER_CATEGORY` to 50+ for a richer corpus |
| Wikipedia API timeout | Increase `timeout=10` to `timeout=20` in `fetch_summary` |
| NLTK `punkt` missing | Already handled by auto-download; re-run the first import cell |

---

## License

MIT — free to use and modify for academic purposes.
