# 🛒 Amazon Electronics Review Sentiment Analysis

A supervised NLP project that predicts the **1–5 star rating of an Amazon Electronics review from its text**. It works on 838,944 labelled reviews with a heavily skewed rating mix (55% are five stars) and a 20,000-review unlabelled test file whose class mix looks very different from training. The project explores the reviews, builds a domain-specific FastText lexicon to measure warranty satisfaction per product, and then compares a TF-IDF baseline with fine-tuned **RoBERTa**, **ELECTRA** and **DeBERTa-v3** (base and large), blends of these models, and a stacking step with reviewer and product features. The final model, an **average of DeBERTa-v3-large and DeBERTa-v3-base (trained on more data), reaches 0.703 micro-F1 on a balanced validation set**, and 97.7% of its predictions are within one star of the true rating. Model size gave the largest single gain; ensembling and reviewer/product features added little.

[![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/mbsoroush/amazon-electronics-review-sentiment-analysis)
![Python](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?style=flat-square)
![PyTorch](https://img.shields.io/badge/Library-PyTorch-EE4C2C?style=flat-square)
![Transformers](https://img.shields.io/badge/Library-Hugging%20Face%20Transformers-FFD21E?style=flat-square)
![scikit-learn](https://img.shields.io/badge/Library-scikit--learn-F7931E?style=flat-square)
![Task](https://img.shields.io/badge/Task-5--Class%20Text%20Classification-6A5ACD?style=flat-square)

## Dataset

The data is hosted on Kaggle and is not stored in this repository:

[Amazon Electronics Reviews on Kaggle](https://www.kaggle.com/datasets/mbsoroush/amazon-electronics-reviews) (`train_data.csv`, `test_data.csv`, `title_brand.csv`)

| File | Rows | Content |
|------|:----:|---------|
| `train_data.csv` | **838,944** | Labelled reviews with the 1–5 star rating (`overall`) |
| `test_data.csv` | **20,000** | Unlabelled reviews to predict |
| `title_brand.csv` | **786,445** | Maps each product (`asin`) to its title and brand |

Every review has a `summary`, the full `reviewText`, helpful `vote`s, a `verified` purchase flag, and a timestamp. All reviews are at least 200 characters long (median about 410, 99th percentile about 3,400).

**Target:** `overall`, the star rating from 1 to 5. The classes are **strongly imbalanced**:

| Stars | 1 | 2 | 3 | 4 | 5 |
|-------|:-:|:-:|:-:|:-:|:-:|
| **Share of reviews** | 9.9% | 6.8% | 9.7% | 18.7% | **55.0%** |

The test file looks different: a first model trained on the natural distribution predicted only about 24% five-star reviews on it, against 55% in training. That mismatch shapes how the training and validation sets are built (see below).

## Workflow

1. **Cleaning:** ratings become integers, helpful votes become numbers, and missing text fields are filled. Rows are never dropped from the test set, so the prediction file keeps its row order.
2. **EDA:** rating distribution, word clouds per sentiment with a log-odds comparison of the words that actually separate positive from negative, top reviewers by helpful votes, review length, best-rated products, top brands, and rating trends over time.
3. **Warranty lexicon:** a FastText model trained on the reviews themselves finds warranty and guarantee synonyms and common misspellings, and the curated lexicon is used to score satisfaction per product.
4. **Balanced sampling:** a class-balanced training set (40,000 reviews per class, 200,000 in total) and a disjoint balanced validation set (3,000 per class, 15,000 in total). Every notebook uses the same sampling code and seed, so all models are judged on exactly the same validation reviews.
5. **Modeling:** TF-IDF + Logistic Regression baseline, then RoBERTa-base and DeBERTa-v3-base fine-tuned on `summary` and `reviewText` as a sentence pair (2 epochs, 256 tokens, fp16, 2 × T4 GPUs).
6. **Ensemble and stacking:** averaged class probabilities of both transformers, then a second-level model with leave-one-out reviewer and product averages, the verified flag, helpful votes, and review length.
7. **Scaling experiments (separate notebooks):** ELECTRA-base, DeBERTa-v3-large (1 epoch) and DeBERTa-v3-base on about 265k reviews for 3 epochs with a new seed. Each fits inside Kaggle's 12-hour session limit and has its own memory fallback and time limit.
8. **Final blend:** the saved predictions (logits) of all five models are loaded in a CPU notebook, checked against the validation labels, compared (how often do the models agree?), blended in several ways, and tested with a paired bootstrap.
9. **Evaluation:** micro-F1 (the main metric), macro-F1, per-class scores, a confusion matrix, "within one star" accuracy, mean absolute error, and an analysis of the most confident mistakes.
10. **Prediction:** the final predictions come from the final blend and are written to `submission_2q.csv` on the original 1–5 scale.

## What the Reviews Show

| Finding | Value |
|---------|-------|
| Verified purchases | 720,389 of 838,944 reviews, with a slightly higher mean rating (4.03 vs 3.95) |
| Top brands by review count, best mean rating | Anker (4.24), AmazonBasics (4.20), Sabrent (4.03) |
| Top brands by review count, lowest mean rating | NETGEAR (3.81), Asus (3.86), Sony (3.92) |
| Most helpful reviewer | Benson Leung, 4,572 helpful votes over 29 reviews |

Words about the product itself (*battery*, *cable*, *sound*, *quality*) show up in both positive and negative reviews, so frequency alone says little about sentiment. The signal is in the words that differ: *worst*, *refund*, *garbage*, *worthless* lean negative, while *exceeded*, *superb*, *pleasantly*, *versatile* lean positive. For the same reason the models keep stop words and negations such as *not*, *no*, and *never*.

### Warranty satisfaction with FastText

A plain search for "warranty" or "guarantee" finds 17,078 reviews. The FastText-based lexicon (24 terms, including typos like *warrenty*, *waranty*, and *guarentee*) finds **18,412**, which is 1,334 more. Across 170 products with at least 10 warranty-related reviews, the mean rating ranges from about 5.0 (Syncwire) and 4.8 (Anker) at the top down to about 1.1 (Lexar) and 1.3 (NETGEAR) at the bottom.

## Results

All scores are on the balanced validation set (3,000 reviews per class). On a balanced set, accuracy equals the mean per-class recall.

| Model | Training data | Micro F1 | Macro F1 |
|-------|---------------|:--------:|:--------:|
| TF-IDF + Logistic Regression | 60k, class-balanced | 0.559 | 0.557 |
| RoBERTa-base | 200k, class-balanced, 2 epochs | 0.685 | 0.686 |
| ELECTRA-base | 200k, class-balanced, 2 epochs | 0.688 | 0.689 |
| DeBERTa-v3-base | 200k, class-balanced, 2 epochs | 0.692 | 0.693 |
| DeBERTa-v3-base, more data | about 265k, class-balanced, 3 epochs, new seed | 0.697 | 0.697 |
| DeBERTa-v3-large | 200k, class-balanced, 1 epoch | 0.701 | 0.700 |
| Ensemble RoBERTa + DeBERTa-v3-base | averaged probabilities (0.7 DeBERTa) | 0.695 | 0.695 |
| **Final blend: DeBERTa-v3-large + DeBERTa-v3-base (265k)** | **averaged probabilities** | **0.703** | **0.703** |

### What the experiments showed

| Change | Effect on micro-F1 | Verdict |
|--------|:------------------:|---------|
| Fine-tuned transformer instead of TF-IDF | +12.6 points | Large and certain |
| DeBERTa-v3-base instead of RoBERTa-base | +0.7 points | Small, consistent with the other base models |
| **Larger model (DeBERTa-v3-large, 1 epoch, vs. base, 2 epochs)** | **+0.8 points** | The biggest single gain |
| More data, a third epoch and a new seed (DeBERTa-v3-base) | +0.5 points | Modest gain |
| Ensemble RoBERTa + DeBERTa-v3-base, over DeBERTa-v3-base alone | +0.25 points | Small, at the level of the run-to-run noise |
| Final blend (large + base with more data), over the best single model (large) | +0.3 points | A paired bootstrap interval of [-0.13, +0.68] points includes zero: **not clearly better** |
| Reviewer and product average ratings (stacking) | about +0.2 points | Within noise, not used in the final model |
| Averaging three to five models, or stacking all five | no further gain (0.700 to 0.704) | The models are strongly correlated |

Retraining RoBERTa with the same settings gave 0.6854 instead of 0.6839, so differences of about 0.2 points or less are noise. Two findings are worth stating plainly: the metadata idea (how generous a reviewer is) did **not** help, and once the large model was included, ensembling barely helped either. About **20% of the validation reviews are wrong for all five models**, which points to label noise rather than missing model capacity.

### Why class balance matters

| Setup | Micro F1 | Macro F1 |
|-------|:--------:|:--------:|
| TF-IDF + LR, 20k, natural class mix | 0.661 | 0.456 |
| RoBERTa-base, 1 epoch, 20k, natural class mix | 0.726 | 0.599 |

On the natural distribution the numbers look better, but they are inflated by the 55% share of five-star reviews, and the macro-F1 shows that the minority classes are poorly recognised. Training and validating on a class-balanced sample matches the roughly balanced test file, and the final model's test predictions are about 20% per class.

### Final model: DeBERTa-v3-large + DeBERTa-v3-base blend

| Stars | Precision | Recall | F1 |
|:-----:|:---------:|:------:|:--:|
| 1 | 0.745 | 0.764 | 0.754 |
| 2 | 0.579 | 0.602 | 0.590 |
| 3 | 0.654 | 0.640 | 0.647 |
| 4 | 0.719 | 0.672 | 0.695 |
| 5 | 0.820 | 0.839 | **0.829** |

**97.7%** of the predictions are within one star of the true rating, with a mean absolute error of 0.32 stars. Five and one stars are recognised best, while two and three stars are the hardest, because the boundary between neighbouring ratings is subjective. The most confident large mistakes are mostly reviews whose text contradicts their rating (for example a five-star review that says not to buy) or mixed reviews that praise one aspect and criticise another.

## Limitations and Next Steps

- The test file has no labels, so the true test score cannot be measured here. Its predicted class mix suggests it is roughly balanced.
- Every choice (models, blend weights, the final blend) was made on the same 15,000 validation reviews, so the validation scores are slightly optimistic. A fresh held-out split would be needed for a paper-quality estimate.
- Only 200k of about 840k reviews are used in most experiments (about 265k in one). The rarest class (2 stars) limits the size of a class-balanced sample.
- The label ceiling looks close: many remaining mistakes are label noise. For context, published results for 5-class review rating on the public Amazon-5 and Yelp-5 benchmarks (XLNet-Large, as reported in the [Funnel-Transformer paper](https://arxiv.org/abs/2006.03236)) are roughly 68% and 73% accuracy; those datasets differ from this one, so the numbers are not directly comparable.
- Ratings are ordered, but cross-entropy treats the classes as unrelated. Ordinal or regression-style losses could reduce errors of two or more stars.
- Not tried: further seeds or longer training of the large model, other large encoders, further pre-training on the review corpus, product title and brand as extra input, cleaning noisy training labels, and a language-model classifier with LoRA.

## Repository Structure

```
AmazonElectronicsReviewSentiment/
├── amazon-electronics-review-sentiment-analysis.ipynb   # EDA, FastText lexicon, RoBERTa, DeBERTa, ensemble, stacking, scaling summary, final blend
├── notebooks/
│   ├── exp1_deberta_large.ipynb          # DeBERTa-v3-large, 1 epoch
│   ├── exp2_electra_base.ipynb           # ELECTRA-base, 2 epochs
│   ├── exp3_deberta_extra_data.ipynb     # DeBERTa-v3-base, ~265k reviews, 3 epochs, new seed
│   └── final_blend.ipynb                 # CPU notebook: checks, blends and bootstrap on the saved predictions
└── README.md
```

## Getting Started

The notebooks were built and run on **Kaggle** with two T4 GPUs and internet access (needed to download the pretrained models), and the simplest way to reproduce them is to open the [Kaggle notebook](https://www.kaggle.com/code/mbsoroush/amazon-electronics-review-sentiment-analysis) and run it there. The saved results of the other notebooks are not part of this repository.

To run locally instead:

1. Clone the repository:
   ```bash
   git clone <this-repository-url>
   cd <repository-folder>
   ```
2. Install the dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn scipy wordcloud gensim torch transformers datasets sentencepiece tiktoken protobuf jupyter
   ```
3. Download the three CSV files from the [Kaggle dataset](https://www.kaggle.com/datasets/mbsoroush/amazon-electronics-reviews) and place them in the project folder.
4. Open the main notebook and update the three paths at the top of the data-loading cell (`TRAIN_PATH`, `TEST_PATH`, `META_PATH`). The defaults are Kaggle paths:
   ```python
   TRAIN_PATH = "path/to/train_data.csv"
   TEST_PATH  = "path/to/test_data.csv"
   META_PATH  = "path/to/title_brand.csv"
   ```
5. Choose the run mode with the `FULL_RUN` switch in the configuration cell of the main notebook:

   | Mode | Training sample | Epochs | Max tokens | Time (2 × T4) |
   |------|-----------------|:------:|:----------:|:-------------:|
   | `FULL_RUN = False` | 4,000 per class | 1 | 192 | about 1 hour |
   | `FULL_RUN = True` | 40,000 per class | 2 | 256 | about 7–8 hours |

6. Launch Jupyter and run the cells in order:
   ```bash
   jupyter notebook amazon-electronics-review-sentiment-analysis.ipynb
   ```

**The experiment notebooks** in `notebooks/` each train one model and save its predictions (`*_val_logits.npy`, `*_test_logits.npy`). Each has a `QUICK` switch for a short pipeline test (about 20 to 30 minutes) before the real run (about 3 to 8 hours on 2 × T4, depending on the model). **The final blend notebook** needs those saved predictions as input, so run the experiment notebooks first. In the main notebook the final-blend cells are skipped on a re-run (`RUN_BLEND = False`) and their saved outputs are kept.

## Learning Objectives

- Explore a large review dataset and find which words actually separate positive from negative sentiment
- Handle a strongly imbalanced multi-class problem and notice a train/test distribution mismatch
- Build a domain-specific FastText lexicon that catches misspellings and synonyms
- Fine-tune transformer models (RoBERTa, ELECTRA, DeBERTa-v3) for text classification on limited GPU time
- Compare model size, extra data, ensembling and extra features fairly, with a paired bootstrap, and report the changes that did not help
- Evaluate beyond accuracy with macro-F1, per-class scores, confusion matrices, and error analysis

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See the [LICENSE](LICENSE) file for details.
