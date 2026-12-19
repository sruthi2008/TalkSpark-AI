"""Builds data/questions.csv: 500 conversation questions, 10 categories x 50.
Each category = 10 topics x 5 question patterns (one pattern per conversation style).
Run:  python build_dataset.py
Extend the CATEGORIES dict (or add hand-written rows) to grow the dataset."""
import csv
from pathlib import Path

STYLE_OCCASIONS = {
    "casual": "First meeting|College|Online conversation",
    "funny": "Friends|College|Online conversation",
    "creative": "Friends|Group discussion|College",
    "deep": "Friends|Family gathering",
    "thought-provoking": "Group discussion|Professional networking|College",
    "professional": "Professional networking|Group discussion",
}

# category: (interest, topics, [(pattern, style, difficulty) x5])
CATEGORIES = {
    "College": ("college",
        ["hostel food", "group projects", "last-minute assignments", "the college canteen", "freshers' parties",
         "attendance rules", "exam week", "placement season", "college fests", "professors' quirks"],
        [("What is the most memorable thing about {x}?", "casual", "easy"),
         ("If {x} were a movie scene, what would happen in it?", "funny", "easy"),
         ("What is one thing about {x} you would change if you were the principal?", "creative", "medium"),
         ("How has {x} shaped the person you are becoming?", "deep", "hard"),
         ("Should colleges do more to improve {x}?", "thought-provoking", "medium")]),
    "Movies and dramas": ("movies",
        ["Bollywood comedies", "superhero films", "K-dramas", "Telugu blockbusters", "horror films",
         "animated films", "sci-fi thrillers", "web series", "film sequels", "biopics"],
        [("Which of the {x} would you recommend to someone who has never watched one?", "casual", "easy"),
         ("If your college life were one of the {x}, what would the title be?", "funny", "easy"),
         ("If you could cast yourself in any of the {x}, which role would you take and why?", "creative", "medium"),
         ("What can {x} teach us about real life that textbooks cannot?", "deep", "hard"),
         ("What is the most overrated thing about {x}?", "thought-provoking", "medium")]),
    "Technology": ("technology",
        ["artificial intelligence", "smartphones", "social media", "video games", "electric cars",
         "coding bootcamps", "smartwatches", "cloud storage", "robotics", "cybersecurity"],
        [("What is one app or gadget related to {x} you cannot live without?", "casual", "easy"),
         ("If you could invent an app to solve one funny college problem using {x}, what would it do?", "funny", "medium"),
         ("If {x} had a personality, what would it be like?", "creative", "easy"),
         ("Is {x} making people more connected or more distracted?", "deep", "hard"),
         ("How will {x} change the way professionals work in the next ten years?", "professional", "medium")]),
    "Food": ("food",
        ["street food", "biryani", "chai and coffee", "desserts", "spicy food",
         "home-cooked meals", "fast food", "breakfast", "pizza toppings", "regional cuisines"],
        [("What is your favourite thing about {x}?", "casual", "easy"),
         ("What is the weirdest opinion you hold about {x}?", "funny", "easy"),
         ("If you opened a restaurant built around {x}, what would you name it?", "creative", "medium"),
         ("What memory does {x} bring back for you?", "deep", "medium"),
         ("How do {x} reflect culture and tradition in your family?", "thought-provoking", "hard")]),
    "Travel": ("travel",
        ["mountain trips", "beach holidays", "road trips", "solo travel", "train journeys",
         "historical places", "backpacking", "city tours", "camping", "international travel"],
        [("What is the best experience you have had with {x}?", "casual", "easy"),
         ("What is the funniest thing that went wrong during {x}?", "funny", "easy"),
         ("If you could plan the perfect itinerary for {x}, where would you go?", "creative", "medium"),
         ("What do {x} teach you that staying at home never could?", "deep", "hard"),
         ("What is one rule everyone should follow when it comes to {x}?", "thought-provoking", "medium")]),
    "Music": ("music",
        ["old Telugu songs", "pop music", "live concerts", "lo-fi beats", "film soundtracks",
         "classical music", "rap and hip-hop", "playlists", "musical instruments", "music festivals"],
        [("What is your all-time favourite pick from {x}?", "casual", "easy"),
         ("If {x} had to describe your mood this week, what would it sound like?", "funny", "easy"),
         ("If you built a road-trip playlist from {x}, what are the first three tracks?", "creative", "medium"),
         ("How do {x} affect your emotions and your productivity?", "deep", "medium"),
         ("Is the quality of {x} getting better or worse over time?", "thought-provoking", "hard")]),
    "Sports": ("sports",
        ["cricket", "football", "badminton", "IPL matches", "esports",
         "kabaddi", "the Olympic Games", "fitness and gym", "chess", "tennis"],
        [("What is your earliest memory of {x}?", "casual", "easy"),
         ("What is the funniest thing you have seen happen around {x}?", "funny", "easy"),
         ("If you could design a new rule for {x}, what would it be?", "creative", "medium"),
         ("What life lessons can {x} teach about teamwork and failure?", "deep", "hard"),
         ("Should {x} get more attention and funding than it does today?", "thought-provoking", "medium")]),
    "Lifestyle": ("lifestyle",
        ["morning routines", "minimalism", "a social media detox", "hobbies", "budgeting as a student",
         "sleep schedules", "fashion trends", "self-improvement", "friendship", "work-life balance"],
        [("What is a small habit related to {x} that improved your life?", "casual", "easy"),
         ("What is the most ridiculous advice you have heard about {x}?", "funny", "easy"),
         ("If you could design your dream day around {x}, what would it look like?", "creative", "medium"),
         ("How has your view of {x} changed since you started college?", "deep", "hard"),
         ("How can {x} help early-career professionals stay productive?", "professional", "medium")]),
    "Funny situations": ("funny",
        ["waking up late for an exam", "sending a message to the wrong person", "forgetting someone's name",
         "a phone dying at a crucial moment", "getting lost on campus", "autocorrect fails",
         "a group project where nobody contributes", "tripping in public", "a video call with the camera on by mistake",
         "mistaking a stranger for a friend"],
        [("What is your funniest story about {x}?", "funny", "easy"),
         ("How would you handle {x} with a completely straight face?", "funny", "medium"),
         ("If a comedy writer turned {x} into a sketch, what would the punchline be?", "creative", "medium"),
         ("What did you learn from {x}, even if it was embarrassing?", "deep", "hard"),
         ("Why do you think {x} is so universally relatable?", "thought-provoking", "medium")]),
    "General knowledge": ("knowledge",
        ["space exploration", "ancient civilizations", "world records", "great inventions", "the deep ocean",
         "famous scientists", "wild animals", "world languages", "unsolved mysteries", "India's history"],
        [("What is the most surprising fact you know about {x}?", "casual", "easy"),
         ("What is the most unbelievable myth about {x}?", "funny", "medium"),
         ("If you could ask an expert on {x} one question, what would it be?", "creative", "medium"),
         ("Why do you think {x} fascinates so many people?", "deep", "medium"),
         ("How might {x} look a hundred years from now?", "thought-provoking", "hard")]),
}

TECH_PRO = {"Technology", "Lifestyle"}


def build():
    rows, qid = [], 1
    for cat, (interest, topics, patterns) in CATEGORIES.items():
        for topic in topics:
            for pattern, style, diff in patterns:
                occ = STYLE_OCCASIONS[style]
                if cat in TECH_PRO and style in ("thought-provoking", "professional"):
                    occ += "|Professional networking"
                tags = "|".join(dict.fromkeys([interest, style, *topic.lower().replace("'", "").split()]))
                rows.append(dict(question_id=f"Q{qid:03d}", question_text=pattern.format(x=topic),
                                 category=cat, interest=interest, occasion=occ,
                                 conversation_style=style, difficulty=diff, tags=tags))
                qid += 1
    out = Path(__file__).parent / "data" / "questions.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} questions to {out}")


if __name__ == "__main__":
    build()
