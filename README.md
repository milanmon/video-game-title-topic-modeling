# Does a Game's Title Reveal Its Genre?

**Topic modeling and zero-shot classification of video game titles**
EE400/EE598 Final Project · University of Washington

This project tests whether the words in video game titles can be modeled into meaningful, interpretable topics, and how those topics map to genre. It compares four unsupervised topic models with two zero-shot classifiers on 922 game titles from Backloggd.

**Main finding:** a title mostly identifies a *franchise* (Pokémon, Fire Emblem, Final Fantasy), and genre follows only when that franchise stays within one genre.

## Research questions

- **RQ1:** Can words in video game titles be modeled into meaningful, interpretable topics?
- **RQ2:** How do those topics map to genre?

## Dataset

[Popular Video Games 1980–2023](https://www.kaggle.com/datasets/arnabchaki/popular-video-games-1980-2023) (Kaggle), scraped from Backloggd. Only the `Title` and `Genres` columns are used. After empty and duplicate titles are removed, 922 unique titles remain.

The data is not stored in this repository. Each notebook downloads it automatically with `kagglehub`.

## Notebooks and workflow

The notebooks follow the project milestones. Each one adds to the cleaning pipeline of the one before it.

| Workflow step | Milestone | Notebook | What it does |
|---|---|---|---|
| Clean the text (basic) | M3 | `VideoGames_kMeans.ipynb` | Removes sequel numbers and punctuation, lowercases, removes stop words |
| Explore: hard clusters | M3 | `VideoGames_kMeans.ipynb` | k-means on TF-IDF + PCA; k chosen by silhouette (k = 12) |
| Clean and preprocess (full) | M4 | `VideoGames_TopicModels_M4.ipynb` | Adds filler-word removal, franchise n-grams (`final_fantasy`), and subword splitting of one-off words |
| Explore: soft topics | M4 | `VideoGames_TopicModels_M4.ipynb` | LDA (k = 12), LSA (k = 4), and NMF (k = 14); k swept from 4 to 30 and chosen by topic quality |
| Explore: meaning-based topics | M5 | `ProjectMilestone5.ipynb` | BERTopic (all-MiniLM-L6-v2 → UMAP → HDBSCAN → c-TF-IDF), using the M4 cleaning |
| Classify: zero-shot | M5 | `ProjectMilestone5.ipynb` | Embedding similarity and NLI (`facebook/bart-large-mnli`) over 15 Backloggd genres, with no training |
| Evaluate against genres | M3–M5 | all three | Silhouette, NPMI, C_V, diversity, topic quality, genre lift, purity, NMI, top-k hit rate, ROC AUC |

## Outputs

`milestone5_outputs/` holds the exported Milestone 5 results:

| File | Contents |
|---|---|
| `Milestone5_Results.xlsx` | Topic assignments for every title, topic–genre lift, zero-shot scores and summaries |
| `bertopic_*.html` | Interactive BERTopic views (intertopic map, bar chart, hierarchy, documents) |
| `bertopic_genre_lift_heatmap.png` | Lift of each genre in each BERTopic topic |
| `zsc_auc_by_genre.png`, `zsc_confusion.png` | Zero-shot results by genre |
| `zsc_nli_scores.csv` | Cached NLI scores, so the slow NLI step doesn't have to be rerun |

The M3 and M4 notebooks show their figures and tables inline.

## How to run

The notebooks were run in Google Colab. A GPU runtime is recommended for Milestone 5, because NLI scoring is slow on a CPU.

1. Open a notebook in Colab or Jupyter.
2. Run all cells. The first cell installs the needed packages:
   - **M3:** `kagglehub`, `wordcloud`
   - **M4:** `kagglehub`, `wordcloud`, `gensim`, `wordsegment`
   - **M5:** `kagglehub`, `gensim`, `wordsegment`, `bertopic`, `sentence-transformers`
3. The dataset downloads automatically. scikit-learn, pandas, matplotlib, PyTorch, and Hugging Face `transformers` come preinstalled in Colab.

## Key results

| Model | Topics | NPMI ↑ | Quality ↑ | Topics tied to a genre |
|---|---|---|---|---|
| k-means (M3) | 12 | – | – | – (silhouette 0.764; 71% of titles in one cluster) |
| LDA (M4) | 12 | −0.466 | 0.263 | 8 / 12 |
| LSA (M4) | 4 | −0.227 | 0.367 | – |
| NMF (M4) | 14 | **−0.121** | **0.414** | 10 / 14 |
| BERTopic (M5) | 29 | −0.269 | 0.358 | **20 / 29** (27.7% outliers) |

Zero-shot (863 titles, 15 genres): NLI picked a correct genre for **41.7%** of titles (top-1), against 35.7% for always guessing "RPG" and 11.1% for random guessing.

## Report

The full write-up is in the final report: [[FILL: report file name]].
