"""Compares TF-IDF vs Semantic model on the SAME queries with the SAME relevance judgements.
Metrics: Precision@5, MRR, NDCG@5 (+ average user rating from data/feedback.csv if present).
Queries are free text only (no metadata boosts), and many use paraphrases not present in the dataset.
Relevant = question whose interest is in the query's interest set AND whose style matches.
Run: python evaluate.py"""
import math
from pathlib import Path
import pandas as pd
from recommender import Engine

# (query text, {relevant interests}, relevant style)
QUERIES = [
    ("something hilarious about cinema", {"movies"}, "funny"),
    ("a funny question about gadgets and apps", {"technology"}, "funny"),
    ("amusing thoughts on films for a college hangout", {"movies", "college"}, "funny"),
    ("imaginative question about holidays and trips", {"travel"}, "creative"),
    ("deep meaningful question about songs", {"music"}, "deep"),
    ("casual chat about cuisine for a first meeting", {"food"}, "casual"),
    ("thought-provoking debate about cricket or football", {"sports"}, "thought-provoking"),
    ("creative idea about hostel and campus life", {"college"}, "creative"),
    ("light easy question about meals and snacks", {"food"}, "casual"),
    ("professional networking talk about software and AI", {"technology"}, "professional"),
    ("funny embarrassing moment story", {"funny"}, "funny"),
    ("interesting facts about science and space for a casual chat", {"knowledge"}, "casual"),
    ("deep reflective question about habits and routines", {"lifestyle"}, "deep"),
    ("creative playlist question for a road trip", {"music"}, "creative"),
    ("comedy question about exams and professors", {"college"}, "funny"),
    ("casual question about travelling to the mountains", {"travel"}, "casual"),
    ("thought-provoking opinion on social media and smartphones", {"technology"}, "thought-provoking"),
    ("amusing question about sports matches", {"sports"}, "funny"),
    ("creative question about dramas and series", {"movies"}, "creative"),
    ("meaningful emotional question about food memories", {"food"}, "deep"),
    ("professional chat about work and career productivity", {"lifestyle"}, "professional"),
    ("casual question about songs and concerts", {"music"}, "casual"),
    ("funny question about travel mishaps", {"travel"}, "funny"),
    ("thought-provoking debate on history and inventions", {"knowledge"}, "thought-provoking"),
]


def dcg(rels):
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def evaluate():
    eng = Engine()
    df = eng.df.set_index("question_id")
    out = {}
    for model in ("tfidf", "semantic"):
        P, M, N = [], [], []
        for text, ints, style in QUERIES:
            rel_ids = set(df.index[(df.interest.isin(ints)) & (df.conversation_style == style)])
            top = eng.raw_top(model, text, k=5)
            rels = [1 if q in rel_ids else 0 for q in top]
            P.append(sum(rels) / 5)
            M.append(next((1 / (i + 1) for i, r in enumerate(rels) if r), 0))
            ideal = dcg([1] * min(5, len(rel_ids)))
            N.append(dcg(rels) / ideal if ideal else 0)
        out[model] = {"Precision@5": sum(P) / len(P), "MRR": sum(M) / len(M), "NDCG@5": sum(N) / len(N)}
    res = pd.DataFrame(out).T.round(3)
    fb = Path(__file__).parent / "data" / "feedback.csv"
    if fb.exists():
        f = pd.read_csv(fb)
        res["Avg rating"] = f.groupby("model_name").user_rating.mean().round(2)
    Path("results").mkdir(exist_ok=True)
    res.to_csv("results/evaluation.csv")
    print(f"Semantic backend: {eng.backend}  |  queries: {len(QUERIES)}\n")
    print(res.to_string())
    return res


if __name__ == "__main__":
    evaluate()
