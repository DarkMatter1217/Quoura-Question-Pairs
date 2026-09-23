<h1 align="center">Quora Duplicate Question Pairs</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/NLP-6A5ACD?style=for-the-badge" alt="NLP">
</p>

<p align="center">Given two questions from Quora, predict whether they are asking the same thing. Includes a small Streamlit app where you can type in two questions and check.</p>

---

## How it works

```mermaid
flowchart LR
    A[Question 1<br/>Question 2] --> B[Clean text<br/>lowercase, expand contractions,<br/>remove symbols]
    B --> C[Hand-made features]
    B --> D[Bag of words<br/>5,000 words per question]
    C --> E[Random Forest]
    D --> E
    E --> F[Duplicate / Not duplicate]
```

Hand-made features (in `helper.py`):

| Group | Examples |
|---|---|
| Word counts | number of words in each question, common words, total words |
| Token features | common non-stopwords, common stopwords, same first word, same last word |
| Length features | difference in length, average length, longest common substring ratio |
| Fuzzy matching | `fuzz.QRatio`, `partial_ratio`, `token_sort_ratio`, `token_set_ratio` (fuzzywuzzy) |

These are joined with a bag-of-words vector for each question (`CountVectorizer`, top 5,000 words).

## Results

Both versions use a Random Forest on the Kaggle Quora Question Pairs dataset, with an 80/20 train/test split.

| Notebook | Features | Pairs used | Test accuracy |
|---|---|---|---|
| `pairs_basic.ipynb` | lengths, word counts, bag of words | 100,000 | **79.4%** |
| `pairs_complete.ipynb` | all features above | 30,000 | 78.2% |

The extra features didn't beat the basic version, but the complete version was trained on less than a third of the data, so the two numbers aren't a fair comparison. A fair test would run both on the same sample.

## Run the app

```bash
git clone https://github.com/DarkMatter1217/Quoura-Question-Pairs.git
cd Quoura-Question-Pairs
pip install -r requirements.txt
streamlit run Project.py
```

Type two questions and press **Find**.

## Files

| File | What it is |
|---|---|
| `Project.py` | Streamlit app |
| `helper.py` | Text cleaning and feature functions used by the app |
| `pairs_basic.ipynb` | First version: simple features plus bag of words |
| `pairs_complete.ipynb` | Final version with all features |
| `model_300000.pkl` | Saved Random Forest model used by the app |
| `cv.pkl` | Saved `CountVectorizer` |
| `trainnn.csv` | Training data |
| `steup.sh` | Streamlit config for deployment |

## Known issues

- `helper.py` loads `stopwords.pkl`, which is not in the repo, so the app will fail until that file is added (it is a pickled list of English stopwords).
- The XGBoost cell in `pairs_complete.ipynb` prints the Random Forest's accuracy by mistake, so there is no real XGBoost result yet.
- The model file (89 MB) and training CSV (61 MB) are committed directly. They should be moved to Git LFS or downloaded separately.
