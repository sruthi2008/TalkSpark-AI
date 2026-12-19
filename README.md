# TalkSpark AI: Intelligent Conversation Discovery & Recommendation Platform

## Run it
```
pip install -r requirements.txt
pip install sentence-transformers      # optional: switches Model 2 to all-MiniLM-L6-v2
python build_dataset.py                # creates data/questions.csv (500 questions)
python evaluate.py                     # TF-IDF vs Semantic: Precision@5, MRR, NDCG@5
python app.py                          # open http://127.0.0.1:5000
```
Without `sentence-transformers` the semantic model automatically falls back to LSA
(TF-IDF + concept expansion + TruncatedSVD). The home page shows which backend is active.
Report your final numbers from a run with the real Sentence Transformer.

## 6. Technical architecture
```
Browser (HTML/CSS/JS)  ->  Flask REST API (app.py)  ->  Engine (recommender.py)
                                                         |- NLP: keyword/interest/style extraction, negation filter
                                                         |- Model 1: TF-IDF + cosine
                                                         |- Model 2: Sentence Transformer (or LSA fallback)
                                                         |- Ranking: similarity + interest/style/occasion boosts
                                                         |          + difficulty filter + MMR diversity
                                                         '- Dataset: data/questions.csv
User ratings -> data/feedback.csv -> evaluate.py (average rating per model)
```
| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, vanilla JS, canvas (wheel, galaxy) |
| Backend | Python 3, Flask |
| ML / NLP | scikit-learn (TF-IDF, SVD), sentence-transformers (optional), NumPy, pandas |
| Storage | CSV files (questions, feedback); favourites in browser localStorage |

## Pipeline (5 stages)
1. Input: occasion, interests, style, free-text description
2. NLP: extract interests/style from text; detect "don't want basic" and exclude easy questions
3. Model: score all 500 questions with TF-IDF or semantic embeddings
4. Rank/filter: add metadata boosts, filter, re-rank for diversity
5. Feedback: 1-5 ratings saved to feedback.csv, used for "Average rating"

## Feature -> endpoint map
Generator `/api/recommend` | Follow-up `/api/followup/<id>` | Similar `/api/similar/<id>` | Silence Rescue `/api/silence`
Interest Bridge `/api/bridge` | Spark Roulette `/api/roulette/<cat>` | Hot Seat `/api/hotseat/<level>` | StoryChain `/api/story`
Personality `/api/quiz` | Debate Arena `/api/debate` | Topic Galaxy `/api/galaxy`

## Honest limitations (good to state in your report)
- Dataset is template-generated (10 topics x 5 patterns per category); add hand-written questions to improve variety.
- Evaluation relevance is defined from metadata (interest + style) on 24 paraphrased queries; collect real ratings for stronger evidence.
- StoryChain, Debate feedback and Silence Rescue are rule/retrieval based, not a generative LLM. You can plug an LLM API into those endpoints later.
