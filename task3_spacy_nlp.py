# task3_spacy_nlp.py

import spacy

# Load spaCy's English language model
nlp = spacy.load("en_core_web_sm")

# Sample Amazon product reviews
reviews = [
    "I love my new Samsung phone! The battery lasts all day and the camera quality is amazing.",
    "This Sony headphone broke after a week. Poor build quality and sound performance.",
    "Apple's MacBook Air is lightweight, fast, and perfect for work on the go!",
    "I’m disappointed with the Dell laptop. It overheats easily and the screen flickers.",
    "The HP printer setup was smooth, and it prints documents quickly. Totally worth it!"
]

# Rule-based sentiment analysis keywords
positive_words = ["love", "amazing", "perfect", "worth", "fast", "smooth", "great"]
negative_words = ["poor", "broke", "disappointed", "overheats", "flickers", "bad"]

print("🧠 Named Entity Recognition (NER) and Sentiment Analysis Results\n")

for review in reviews:
    doc = nlp(review)

    # Extract named entities (brands/products)
    entities = [ent.text for ent in doc.ents]

    # Simple sentiment scoring
    sentiment_score = 0
    for word in review.lower().split():
        if word in positive_words:
            sentiment_score += 1
        elif word in negative_words:
            sentiment_score -= 1

    sentiment = "Positive 😊" if sentiment_score > 0 else "Negative 😞" if sentiment_score < 0 else "Neutral 😐"

    # Display results
    print(f"Review: {review}")
    print(f"Entities: {entities if entities else 'No named entities found'}")
    print(f"Sentiment: {sentiment}")
    print("-" * 80)
