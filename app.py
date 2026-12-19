"""TalkSpark AI - Flask backend.  Run: python app.py  ->  http://127.0.0.1:5000"""
import csv
import random
import re
from datetime import datetime
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from recommender import Engine, INTEREST_ALIAS, INTEREST_WORDS, detect, tokens

app = Flask(__name__)
eng = Engine()
FEEDBACK = Path(__file__).parent / "data" / "feedback.csv"

# ---------- static banks (small, extend freely) -------------------------------------------------
BRIDGES = {
    frozenset(["gaming", "movies"]): "Video game adaptations",
    frozenset(["technology", "music"]): "AI-created music",
    frozenset(["sports", "travel"]): "Famous stadiums around the world",
    frozenset(["food", "travel"]): "Street food around the world",
    frozenset(["movies", "music"]): "Film soundtracks and background scores",
    frozenset(["gaming", "technology"]): "VR, AI and the future of gaming",
    frozenset(["sports", "technology"]): "Technology in sports (DRS, wearables)",
    frozenset(["movies", "travel"]): "Filming locations worth visiting",
    frozenset(["food", "movies"]): "Iconic food scenes in films",
    frozenset(["music", "travel"]): "Songs for road trips",
    frozenset(["gaming", "sports"]): "Esports vs traditional sports",
    frozenset(["books", "movies"]): "Book vs film adaptations",
    frozenset(["college", "food"]): "Canteen and hostel food reviews",
    frozenset(["technology", "food"]): "Food-delivery apps and AI recipes",
    frozenset(["lifestyle", "travel"]): "Slow travel and digital detox",
}
WYR = [("have the ability to fly", "be able to read minds"), ("never use social media again", "never watch a movie again"),
       ("travel only by train forever", "travel only by road forever"), ("live in a mountain cabin", "live on a beach island"),
       ("always be 10 minutes late", "always be 20 minutes early"), ("have unlimited biryani", "have unlimited desserts"),
       ("speak every language", "play every instrument")]
FACTS = ["Honey never spoils; edible honey has been found in ancient Egyptian tombs.",
         "A day on Venus is longer than a year on Venus.", "Octopuses have three hearts.",
         "India's Chandrayaan-3 was the first mission to land near the Moon's south pole.",
         "The first computer bug was a real moth found in a relay in 1947."]
DEBATES = [("Technology makes students more productive", "Yes, technology makes learning easier.", "No, technology also creates distractions."),
           ("Online classes are better than offline classes", "Yes, they are flexible and accessible.", "No, they reduce interaction and focus."),
           ("Social media does more good than harm", "Yes, it connects people and spreads ideas.", "No, it harms attention and mental health."),
           ("Attendance should not be compulsory in college", "Agree: students learn in different ways.", "Disagree: discipline and participation matter.")]
STORY_OPEN = {
    "comedy": "One day, a student entered college and discovered that the entire campus had disappeared from the map...",
    "mystery": "Every night at 11:11, the library's lights turned on by themselves, and one book was always missing by morning...",
    "adventure": "The old map in the hostel attic marked an X right underneath the college playground...",
    "fantasy": "On the first day of term, the college bell rang and a dragon asked to see everyone's ID cards...",
}
STORY_NEXT = {
    "comedy": ["Everyone panicked, until the canteen uncle calmly said the {k} had always been the real campus.",
               "The principal announced a surprise test on the {k}, and nobody was sure whether that was a joke.",
               "A group chat named '{k} survivors' instantly got 500 members."],
    "mystery": ["Nobody noticed that the {k} had been leaving footprints that stopped at a wall.",
                "The only clue was a note that mentioned the {k} and a time: 3:07 a.m.",
                "A hidden door behind the {k} slowly creaked open."],
    "adventure": ["The team packed supplies, but the {k} turned out to be a clue, not a treasure.",
                  "A river appeared out of nowhere, and the {k} was the only bridge across.",
                  "Halfway up the cliff, the {k} began to glow."],
    "fantasy": ["The dragon nodded politely and pointed at the {k}, which began to float.",
                "A tiny wizard hopped out of the {k} and declared the semester cancelled.",
                "The {k} unfolded into a staircase made of starlight."],
}
STORY_TWIST = "And then they woke up, only to find the {k} sitting on the bed, wearing their college ID card."
FRAMES = {"funny": "Plot twist question: {q}", "friendly": "That sounds lovely! {q}", "curious": "Ooh, tell me more. {q}",
          "simple": "{q}", "interesting": "Here's one to stretch the conversation: {q}"}
QUIZ = [("At a party you usually...", ["Tell stories", "Find new topics", "Crack jokes", "Talk about big ideas", "Ask questions"]),
        ("Your best conversation was...", ["Sharing memories", "Discovering something new", "Laughing non-stop", "A meaningful late-night talk", "Learning about the other person"]),
        ("A silence falls. You...", ["Share a quick anecdote", "Suggest a random topic", "Make a joke", "Ask a 'what if' question", "Ask them something about themselves"]),
        ("Your ideal topic is...", ["Experiences", "Unusual facts", "Funny situations", "Life and values", "Their opinions"]),
        ("Friends describe you as...", ["The storyteller", "The explorer", "The funny one", "The thinker", "The listener"])]
PROFILES = [("The Storyteller", "Enjoys sharing experiences", "casual"), ("The Explorer", "Likes discovering new topics", "creative"),
            ("The Comedian", "Prefers light-hearted conversations", "funny"), ("The Deep Thinker", "Enjoys meaningful discussions", "deep"),
            ("The Curious Mind", "Loves asking questions", "thought-provoking")]


def num(v, default=5):
    try: return int(v)
    except (TypeError, ValueError): return default


# ---------- pages & core recommendation -----------------------------------------------------------
@app.get("/")
def home():
    return render_template("index.html", backend=eng.backend)


@app.post("/api/recommend")
def recommend():
    d = request.get_json(force=True)
    model = d.get("model", "semantic")
    res = eng.recommend(d.get("occasion"), d.get("interests", []), d.get("style"), d.get("description", ""),
                        model if model in ("tfidf", "semantic") else "semantic", num(d.get("k")), d.get("exclude", []))
    return jsonify(results=res, backend=eng.backend)


@app.get("/api/followup/<qid>")
def followup(qid):
    q = eng.by_id(qid)
    generic = {"funny": ["What is the funniest part of your answer?", "Who in your life would answer this in the silliest way?"],
               "deep": ["What experience made you feel that way?", "Has your answer changed over the years?"],
               "creative": ["What would the next step of that idea be?", "Who would you build it with?"],
               "professional": ["How would you apply that at work?", "What skill would that need?"]}
    base = generic.get(q["style"], ["What story is behind your answer?", "How would your best friend answer this differently?"])
    return jsonify(followups=base + [s["question"] for s in eng.similar(qid, 1)])


@app.get("/api/similar/<qid>")
def similar(qid):
    return jsonify(results=eng.similar(qid, 5))


@app.post("/api/feedback")
def feedback():
    d = request.get_json(force=True)
    new = not FEEDBACK.exists()
    with open(FEEDBACK, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new: w.writerow(["user_id", "question_id", "model_name", "user_rating", "user_feedback", "timestamp"])
        w.writerow([d.get("user_id", "anon"), d.get("question_id"), d.get("model_name", "semantic"),
                    max(1, min(5, num(d.get("rating"), 3))), d.get("feedback", ""), datetime.utcnow().isoformat()])
    return jsonify(ok=True)


# ---------- Feature 1: Silence Rescue -------------------------------------------------------------
@app.post("/api/silence")
def silence():
    d = request.get_json(force=True)
    msg, style = d.get("message", ""), d.get("style", "friendly")
    topics = detect(msg, INTEREST_WORDS)
    res = eng.recommend(interests=topics, description=msg, style=None, model="semantic", k=3)
    frame = FRAMES.get(style, "{q}")
    return jsonify(topics=topics, replies=[frame.format(q=r["question"]) for r in res])


# ---------- Feature 2: Interest Bridge ------------------------------------------------------------
@app.post("/api/bridge")
def bridge():
    d = request.get_json(force=True)
    a, b = [x.lower() for x in d.get("a", [])], [x.lower() for x in d.get("b", [])]
    shared = sorted(set(a) & set(b))
    ideas = []
    for x in a:
        for y in b:
            if x != y:
                idea = BRIDGES.get(frozenset([x, y]), f"Where {x} and {y} overlap")
                q = eng.recommend(interests=[x, y], description=f"{idea} {x} {y}", k=1)[0]["question"]
                ideas.append(dict(pair=f"{x} + {y}", idea=idea, question=q))
    return jsonify(shared=shared, ideas=ideas[:6])


# ---------- Feature 3 & 6: Spark Roulette / Hot Seat ---------------------------------------------
@app.get("/api/roulette/<cat>")
def roulette(cat):
    if cat == "Would you rather?":
        a, b = random.choice(WYR); text = f"Would you rather {a} or {b}?"
    elif cat == "Random facts":
        text = random.choice(FACTS)
    elif cat == "Funny questions":
        text = eng.sample(1, interest="funny")[0]["question"]
    elif cat == "Childhood memories":
        text = random.choice(["What game did you play for hours as a child?", "What was your favourite cartoon, and why?",
                              "What is the first gadget you remember being obsessed with?", "Which school memory still makes you smile?"])
    elif cat == "Hypothetical situations":
        text = eng.sample(1, conversation_style="creative")[0]["question"]
    elif cat == "Quick debates":
        t = random.choice(DEBATES); text = f"Quick debate: {t[0]}. Pick a side in 10 seconds!"
    else:
        text = eng.sample(1, interest="travel")[0]["question"]
    return jsonify(category=cat, text=text)


@app.get("/api/hotseat/<level>")
def hotseat(level):
    diff, secs = {"easy": ("easy", 15), "medium": ("medium", 25), "challenging": ("hard", 40)}.get(level, ("easy", 15))
    qs = eng.sample(5, difficulty=diff)
    return jsonify(seconds=secs, questions=[q["question"] for q in qs])


# ---------- Feature 4: StoryChain -----------------------------------------------------------------
@app.post("/api/story")
def story():
    d = request.get_json(force=True)
    genre, turns = d.get("genre", "comedy"), d.get("turns", [])
    if genre not in STORY_OPEN: genre = "comedy"
    if not turns:
        return jsonify(text=STORY_OPEN[genre])
    words = [w for w in tokens(turns[-1]) if len(w) > 4 and not w.endswith(("ed", "ing", "ly"))] or ["mystery"]
    key = max(words, key=len)
    if d.get("unexpected_ending") and len(turns) >= 3:
        return jsonify(text=STORY_TWIST.format(k=key), end=True)
    return jsonify(text=random.choice(STORY_NEXT[genre]).format(k=key))


# ---------- Feature 5: Conversation Personality Explorer -------------------------------------------
@app.get("/api/quiz")
def quiz():
    return jsonify(questions=[dict(q=q, options=o) for q, o in QUIZ])


@app.post("/api/quiz")
def quiz_result():
    ans = request.get_json(force=True).get("answers", [])
    counts = [0] * 5
    for a in ans:
        if isinstance(a, int) and 0 <= a < 5: counts[a] += 1
    name, desc, style = PROFILES[max(range(5), key=lambda i: counts[i])]
    return jsonify(profile=name, description=desc, style=style,
                   note="A fun preference profile, not a psychological assessment.")


# ---------- Feature 7: Debate Arena ---------------------------------------------------------------
@app.get("/api/debate/topics")
def debate_topics():
    return jsonify(topics=[dict(topic=t, a=a, b=b) for t, a, b in DEBATES])


@app.post("/api/debate")
def debate():
    d = request.get_json(force=True)
    topic, text = d.get("topic", ""), d.get("argument", "")
    words, sents = tokens(text), [s for s in re.split(r"[.!?]+", text) if s.strip()]
    connectors = len(re.findall(r"\b(because|for example|for instance|therefore|however|since|as a result)\b", text.lower()))
    overlap = len(set(w for w in tokens(topic) if len(w) > 3) & set(words)) / max(1, len(set(w for w in tokens(topic) if len(w) > 3)))
    clarity = 10 if 8 <= len(words) / max(1, len(sents)) <= 24 else 6
    scores = {"Clarity": clarity if words else 0, "Supporting reasons": min(10, connectors * 3 + (2 if len(sents) > 2 else 0)),
              "Relevance": round(min(10, overlap * 14)), "Organisation": min(10, len(sents) * 2 + (2 if connectors else 0))}
    tips = []
    if scores["Supporting reasons"] < 6: tips.append("Add a reason with 'because' and a real example.")
    if scores["Relevance"] < 6: tips.append("Mention the key words of the topic so your point stays on track.")
    if scores["Organisation"] < 6: tips.append("Use 3-4 sentences: claim, reason, example, conclusion.")
    if scores["Clarity"] < 8: tips.append("Keep sentences between 8 and 24 words.")
    return jsonify(scores=scores, tips=tips or ["Strong argument. Try answering the opposing side next."])


# ---------- Feature 8: Topic Galaxy ---------------------------------------------------------------
@app.get("/api/galaxy")
def galaxy():
    names, S = eng.centroid_similarity()
    edges = set()
    for i, n in enumerate(names):
        for j in sorted(range(len(names)), key=lambda j: -S[i][j])[1:3]:
            edges.add(tuple(sorted((n, names[j]))))
    return jsonify(nodes=names, edges=sorted(edges))


@app.get("/api/galaxy/<node>")
def galaxy_node(node):
    names, S = eng.centroid_similarity()
    if node not in names: return jsonify(error="unknown topic"), 404
    i = names.index(node)
    related = [names[j] for j in sorted(range(len(names)), key=lambda j: -S[i][j])[1:4]]
    topics = eng.df[eng.df.interest == node].tags.str.split("|").str[2:].str.join(" ").unique()[:6].tolist()
    return jsonify(related=related, subtopics=topics, questions=[q["question"] for q in eng.sample(3, interest=node)])


@app.get("/api/home")
def home_data():
    day = datetime.utcnow().timetuple().tm_yday
    random.seed(day)
    daily = eng.df.sample(1, random_state=day).iloc[0].question_text
    trending = random.sample(sorted(eng.df.interest.unique()), 5)
    random.seed()
    return jsonify(daily=daily, trending=trending, icebreakers=[q["question"] for q in eng.sample(3, conversation_style="casual")])


if __name__ == "__main__":
    app.run(debug=True)
