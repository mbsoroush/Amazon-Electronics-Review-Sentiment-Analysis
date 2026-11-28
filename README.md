# ✒️ Sentiment Analysis of Amazon Electronics Reviews

A supervised NLP project that predicts the **1–5 star rating of an Amazon Electronics review from its text**. It works on 838,944 labelled reviews with a heavily skewed rating mix (55% are five stars) and a 20,000-review unlabelled test file whose class mix looks very different from training. The project explores the reviews, builds a domain-specific FastText lexicon to measure warranty satisfaction per product, and then compares a TF-IDF baseline with fine-tuned **RoBERTa** and **DeBERTa-v3**, an ensemble of the two, and a stacking step with reviewer and product features. The final model, a **RoBERTa + DeBERTa ensemble, reaches 0.695 micro-F1 on a balanced validation set**, and 97.6% of its predictions are within one star of the true rating.

[![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/mbsoroush/amazon-electronics-review-sentiment-analysis)
![Python](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?style=flat-square)
![PyTorch](https://img.shields.io/badge/Library-PyTorch-EE4C2C?style=flat-square)
![Transformers](https://img.shields.io/badge/Library-Hugging%20Face%20Transformers-FFD21E?style=flat-square)
![scikit-learn](https://img.shields.io/badge/Library-scikit--learn-F7931E?style=flat-square)
![Task](https://img.shields.io/badge/Task-5--Class%20Text%20Classification-6A5ACD?style=flat-square)

## 📦 Dataset

The data is hosted on Kaggle and is not stored in this repository:

👉 [Amazon Electronics Reviews on Kaggle](https://www.kaggle.com/datasets/mbsoroush/amazon-electronics-reviews) (`train_data.csv`, `test_data.csv`, `title_brand.csv`)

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

## 🔄 Workflow

1. **Cleaning:** ratings become integers, helpful votes become numbers, and missing text fields are filled. Rows are never dropped from the test set, so the prediction file keeps its row order.
2. **EDA:** rating distribution, word clouds per sentiment with a log-odds comparison of the words that actually separate positive from negative, top reviewers by helpful votes, review length, best-rated products, top brands, and rating trends over time.
3. **Warranty lexicon:** a FastText model trained on the reviews themselves finds warranty and guarantee synonyms and common misspellings, and the curated lexicon is used to score satisfaction per product.
4. **Balanced sampling:** a class-balanced training set (40,000 reviews per class, 200,000 in total) and a disjoint balanced validation set (3,000 per class, 15,000 in total), with the same sample and seed for every model.
5. **Modeling:** TF-IDF + Logistic Regression baseline, then RoBERTa-base and DeBERTa-v3-base fine-tuned on `summary` and `reviewText` as a sentence pair (2 epochs, 256 tokens, fp16, 2 × T4 GPUs).
6. **Ensemble and stacking:** averaged class probabilities of both transformers, then a second-level model with leave-one-out reviewer and product averages, the verified flag, helpful votes, and review length.
7. **Evaluation:** micro-F1 (the main metric), macro-F1, per-class scores, a confusion matrix, "within one star" accuracy, mean absolute error, and an analysis of the most confident mistakes.
8. **Prediction:** the final predictions are written to `submission_2q.csv` on the original 1–5 scale.

## 🔍 What the Reviews Show

| Finding | Value |
|---------|-------|
| Verified purchases | 720,389 of 838,944 reviews, with a slightly higher mean rating (4.03 vs 3.95) |
| Top brands by review count, best mean rating | Anker (4.24), AmazonBasics (4.20), Sabrent (4.03) |
| Top brands by review count, lowest mean rating | NETGEAR (3.81), Asus (3.86), Sony (3.92) |
| Most helpful reviewer | Benson Leung, 4,572 helpful votes over 29 reviews |

Words about the product itself (*battery*, *cable*, *sound*, *quality*) show up in both positive and negative reviews, so frequency alone says little about sentiment. The signal is in the words that differ: *worst*, *refund*, *garbage*, *worthless* lean negative, while *exceeded*, *superb*, *pleasantly*, *versatile* lean positive. For the same reason the models keep stop words and negations such as *not*, *no*, and *never*.

### 🛡️ Warranty satisfaction with FastText

A plain search for "warranty" or "guarantee" finds 17,078 reviews. The FastText-based lexicon (24 terms, including typos like *warrenty*, *waranty*, and *guarentee*) finds **18,412**, which is 1,334 more. Across 170 products with at least 10 warranty-related reviews, the mean rating ranges from about 5.0 (Syncwire) and 4.8 (Anker) at the top down to about 1.1 (Lexar) and 1.3 (NETGEAR) at the bottom.

## 📊 Results

All scores are on the balanced validation set (3,000 reviews per class). On a balanced set, accuracy equals the mean per-class recall.

| Model | Training data | Micro F1 | Macro F1 |
|-------|---------------|:--------:|:--------:|
| TF-IDF + Logistic Regression | 60k, class-balanced | 0.559 | 0.557 |
| RoBERTa-base | 200k, class-balanced, 2 epochs | 0.685 | 0.686 |
| DeBERTa-v3-base | 200k, class-balanced, 2 epochs | 0.692 | 0.693 |
| **Ensemble (0.7 DeBERTa + 0.3 RoBERTa)** | **averaged probabilities** | **0.695** | **0.695** |
| Stacking with reviewer/product features | 5-fold CV on the validation rows | 0.697 | 0.697 |

The stacking step gains about 0.002 over the ensemble in cross-validation, which is below the threshold set in the notebook for replacing it, so the **ensemble stays the final model**.

### ⚖️ Why class balance matters

| Setup | Micro F1 | Macro F1 |
|-------|:--------:|:--------:|
| TF-IDF + LR, 20k, natural class mix | 0.661 | 0.456 |
| RoBERTa-base, 1 epoch, 20k, natural class mix | 0.726 | 0.599 |

On the natural distribution the numbers look better, but they are inflated by the 55% share of five-star reviews, and the macro-F1 shows that the minority classes are poorly recognised. Training and validating on a class-balanced sample matches the roughly balanced test file, and the final model's test predictions are about 20% per class.

### 🏆 Final model: RoBERTa + DeBERTa ensemble

| Stars | Precision | Recall | F1 |
|:-----:|:---------:|:------:|:--:|
| 1 | 0.750 | 0.742 | 0.746 |
| 2 | 0.566 | 0.602 | 0.583 |
| 3 | 0.638 | 0.633 | 0.635 |
| 4 | 0.707 | 0.671 | 0.688 |
| 5 | 0.822 | 0.826 | **0.824** |

**97.6%** of the predictions are within one star of the true rating, with a mean absolute error of 0.33 stars. Five and one stars are recognised best, while two and three stars are the hardest, because the boundary between neighbouring ratings is subjective. The most confident large mistakes are mostly reviews whose text contradicts their rating (for example a five-star review that says not to buy) or mixed reviews that praise one aspect and criticise another.

## ⚠️ Limitations and Next Steps

- The test file has no labels, so the true test score cannot be measured. Its predicted class mix suggests it is roughly balanced.
- Only 200k of about 840k reviews are used. Classes 1–3 have more data available, so a larger balanced sample is possible.
- Ratings are ordered, but cross-entropy treats the classes as unrelated. Ordinal or regression-style losses could reduce errors of two or more stars.
- A larger model (such as DeBERTa-v3-large), more epochs with early stopping, or several seeds would be the next steps with more GPU time.

## 📁 Repository Structure

```
AmazonElectronicsReviewSentiment/
├── amazon-electronics-review-sentiment-analysis.ipynb   # EDA, FastText lexicon, transformers, ensemble, stacking
└── README.md
```

## 🚀 Getting Started

The notebook was built and run on **Kaggle** with two T4 GPUs and internet access (needed to download the pretrained models), and the simplest way to reproduce it is to open the [Kaggle notebook](https://www.kaggle.com/code/mbsoroush/amazon-electronics-review-sentiment-analysis) and run it there.

To run it locally instead:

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
4. Open the notebook and update the three paths at the top of the data-loading cell (`TRAIN_PATH`, `TEST_PATH`, `META_PATH`). The defaults are Kaggle paths:
   ```python
   TRAIN_PATH = "path/to/train_data.csv"
   TEST_PATH  = "path/to/test_data.csv"
   META_PATH  = "path/to/title_brand.csv"
   ```
5. Choose the run mode with the `FULL_RUN` switch in the configuration cell:

   | Mode | Training sample | Epochs | Max tokens | Time (2 × T4) |
   |------|-----------------|:------:|:----------:|:-------------:|
   | `FULL_RUN = False` | 4,000 per class | 1 | 192 | about 1 hour |
   | `FULL_RUN = True` | 40,000 per class | 2 | 256 | about 7–8 hours |

6. Launch Jupyter and run the cells in order:
   ```bash
   jupyter notebook amazon-electronics-review-sentiment-analysis.ipynb
   ```

## 🎯 Learning Objectives

- Explore a large review dataset and find which words actually separate positive from negative sentiment
- Handle a strongly imbalanced multi-class problem and notice a train/test distribution mismatch
- Build a domain-specific FastText lexicon that catches misspellings and synonyms
- Fine-tune transformer models (RoBERTa, DeBERTa-v3) for text classification on limited GPU time
- Combine models with probability averaging and stacking, and judge each step with a fair validation set
- Evaluate beyond accuracy with macro-F1, per-class scores, confusion matrices, and error analysis
