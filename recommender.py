"""TalkSpark recommendation engine.
Model 1 - TF-IDF (word importance + cosine similarity)
Model 2 - Semantic: Sentence Transformer (all-MiniLM-L6-v2) when installed; otherwise an LSA
          fallback (TF-IDF + concept expansion + TruncatedSVD) so the project runs anywhere."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

DATA = Path(__file__).parent / "data" / "questions.csv"

# ---- lexicons for NLP step (keyword extraction) -------------------------------------------------
INTEREST_WORDS = {
    "college": "college campus hostel exam exams professor fest freshers class classes student students assignment placement canteen university",
    "movies": "movie movies film films cinema drama dramas series bollywood hollywood actor actress kdrama watch watching",
    "technology": "technology tech gadget gadgets app apps ai software smartphone phone computer coding gaming games robot internet",
    "food": "food eating eat cuisine dish dishes meal snack snacks restaurant biryani chai coffee cooking recipe",
    "travel": "travel travelling traveling trip trips journey vacation holiday tourism adventure destination destinations",
    "music": "music song songs playlist band singer concert concerts guitar lyrics",
    "sports": "sports sport cricket football match matches athlete player gym fitness badminton",
    "lifestyle": "lifestyle habit habits routine routines fashion hobby hobbies productivity wellness",
    "funny": "funny hilarious humour humor comedy laugh joke jokes embarrassing awkward",
    "knowledge": "facts fact history science space knowledge mystery mysteries inventions animals",
}
STYLE_WORDS = {
    "funny": "funny hilarious humour humor comedy laugh joke silly",
    "casual": "casual chill relaxed light easy simple",
    "creative": "creative imaginative invent design imagine",
    "deep": "deep meaningful emotional personal reflective",
    "professional": "professional career networking business work",
    "thought-provoking": "thought-provoking provoking debate opinion philosophical controversial",
}
# UI interests that are not dataset interests -> text used to search for them
INTEREST_ALIAS = {"gaming": "video games gaming esports technology", "books": "books reading novels authors knowledge"}

# concept groups used by the LSA fallback so that paraphrases land close together
CONCEPTS = [
    "funny hilarious humorous comedy comic amusing laugh humour joke embarrassing",
    "movie movies film films cinema drama dramas series bollywood biopics blockbusters kdramas",
    "technology tech gadget gadgets app apps ai software smartphones computers robotics cybersecurity gaming",
    "food eating cuisine dishes meal meals snacks restaurant biryani desserts breakfast",
    "travel trip trips journey journeys vacation holiday tourism travelling backpacking camping itinerary",
    "music songs song playlist playlists band singer concerts soundtracks tracks",
    "sports sport game match athlete cricket football kabaddi fitness gym chess tennis",
    "college campus university student students hostel exam professors canteen",
    "creative imaginative invent design imagine original",
    "deep meaningful emotional reflective memory personal",
    "debate opinion controversial overrated thought-provoking",
    "professional career work networking productivity",
]
CONCEPT_OF = {}
for i, g in enumerate(CONCEPTS):
    for w in g.split():
        CONCEPT_OF.setdefault(w, []).append(f"concept{i}")


def tokens(text):
    return re.findall(r"[a-z][a-z\-']+", text.lower())


def detect(text, lexicon):
    toks = set(tokens(text))
    return [k for k, v in lexicon.items() if toks & set(v.split())]


def expand(text):
    extra = [c for t in tokens(text) for c in CONCEPT_OF.get(t, [])]
    return text + " " + " ".join(extra)


class Engine:
    def __init__(self, prefer_transformer=True):
        self.df = pd.read_csv(DATA).fillna("")
        self.docs = (self.df.question_text + " " + self.df.category + " " + self.df.interest + " "
                     + self.df.tags.str.replace("|", " ") + " " + self.df.conversation_style).tolist()
        # Model 1: TF-IDF
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.X_tfidf = self.tfidf.fit_transform(self.docs)
        # Model 2: semantic
        self.backend, self.st_model = "lsa-fallback", None
        if prefer_transformer:
            try:
                from sentence_transformers import SentenceTransformer
                self.st_model = SentenceTransformer("all-MiniLM-L6-v2")
                self.E = self.st_model.encode(self.docs, normalize_embeddings=True)
                self.backend = "sentence-transformer"
            except Exception:
                self.st_model = None
        if self.st_model is None:
            self.lsa_vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
            M = self.lsa_vec.fit_transform([expand(d) for d in self.docs])
            self.svd = TruncatedSVD(n_components=40, random_state=42)
            self.E = normalize(self.svd.fit_transform(M))
        self.sim = self.E @ self.E.T

    # ---- scoring ----------------------------------------------------------------------------
    def scores(self, model, text):
        if model == "tfidf":
            return cosine_similarity(self.tfidf.transform([text]), self.X_tfidf).ravel()
        if self.st_model is not None:
            q = self.st_model.encode([text], normalize_embeddings=True)
        else:
            q = normalize(self.svd.transform(self.lsa_vec.transform([expand(text)])))
        return (self.E @ q.T).ravel()

    def raw_top(self, model, text, k=5):
        """Pure model ranking (no metadata boosts) - used for fair evaluation."""
        return list(self.df.question_id.iloc[np.argsort(-self.scores(model, text))[:k]])

    def _row(self, i, score, model):
        r = self.df.iloc[i]
        return dict(question_id=r.question_id, question=r.question_text, category=r.category, interest=r.interest,
                    style=r.conversation_style, difficulty=r.difficulty, occasion=r.occasion.split("|"),
                    score=round(float(score), 3), model=model)

    # ---- stages 2-4: NLP -> model -> ranking & filtering ---------------------------------------
    def recommend(self, occasion=None, interests=(), style=None, description="", model="semantic", k=5, exclude=()):
        desc = description or ""
        interests = [i.lower() for i in interests]
        inferred = detect(desc, INTEREST_WORDS)
        all_int = list(dict.fromkeys(interests + inferred))
        style = (style or "").lower() or (detect(desc, STYLE_WORDS) or [None])[0]
        extra = " ".join(INTEREST_ALIAS.get(i, i) for i in all_int)
        text = " ".join(x for x in [desc, extra, style or "", occasion or ""] if x)
        s = self.scores(model, text or "conversation")
        final = s.copy()
        dataset_int = {INTEREST_ALIAS[i].split()[-1] if i in INTEREST_ALIAS else i for i in all_int}
        for idx, r in enumerate(self.df.itertuples()):
            if r.interest in dataset_int: final[idx] += 0.25
            if style and r.conversation_style == style: final[idx] += 0.15
            if occasion and occasion.lower() in r.occasion.lower(): final[idx] += 0.10
        if re.search(r"(don'?t|do not|no|not|without).{0,20}(basic|simple|boring|easy)", desc.lower()):
            final[(self.df.difficulty == "easy").values] -= 1          # filtering constraint
        final[self.df.question_id.isin(exclude).values] -= 5
        # diversity re-ranking (MMR): avoid k near-identical questions
        cand = list(np.argsort(-final)[:60]); order = []
        cap = -(-k // max(1, len(dataset_int)))          # spread results across the chosen interests
        ints = self.df.interest.values
        pen = 1.0 if len(dataset_int) > 1 else 0.4      # single topic: allow similar wording, never drift off-topic
        while cand and len(order) < k:
            pool = [i for i in cand if sum(ints[j] == ints[i] for j in order) < cap] or cand
            best = max(pool, key=lambda i: final[i] - (pen * max(self.sim[i][j] for j in order) if order else 0))
            order.append(best); cand.remove(best)
        return [self._row(i, final[i], model) for i in order]

    def similar(self, qid, k=5):
        i = int(self.df.index[self.df.question_id == qid][0])
        order = [j for j in np.argsort(-self.sim[i]) if j != i][:k]
        return [self._row(j, self.sim[i][j], "semantic") for j in order]

    def by_id(self, qid):
        i = int(self.df.index[self.df.question_id == qid][0])
        return self._row(i, 1.0, "lookup")

    def sample(self, n=1, **filters):
        d = self.df
        for col, val in filters.items():
            if val: d = d[d[col] == val]
        d = d.sample(min(n, len(d)))
        return [self._row(int(i), 1.0, "random") for i in d.index]

    def centroid_similarity(self):
        names = sorted(self.df.interest.unique())
        C = normalize(np.array([self.E[(self.df.interest == n).values].mean(axis=0) for n in names]))
        return names, C @ C.T
