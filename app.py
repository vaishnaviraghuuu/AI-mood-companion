
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(
    page_title="AI Mood Companion",
    page_icon="😎",
    layout="centered"
)

st.markdown("""
<style>

.stApp {
    background: linear-gradient(to bottom right, #0f172a, #1e293b);
    color: white;
}

h1, h2, h3, p {
    color: white;
}

div.stButton > button {
    background-color: #8b5cf6;
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    border: none;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #7c3aed;
    color: white;
}

.stTextArea textarea {
    border-radius: 12px;
    background-color: #111827;
    color: white;
}

.mood-card {
    background-color: rgba(255,255,255,0.08);
    padding: 25px;
    border-radius: 20px;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

texts = [
    "i feel amazing today",
    "i am so happy",
    "life is beautiful",
    "i feel excited and motivated",

    "i feel very sad",
    "i want to cry",
    "i feel lonely",
    "nothing is going right",

    "i am extremely angry",
    "i hate everything",
    "i am frustrated",
    "this makes me mad",

    "i feel anxious",
    "i am stressed",
    "i am nervous",
    "i keep overthinking",

    "i feel normal",
    "today was okay",
    "nothing special happened",
    "i feel neutral"
]

labels = [
    "happy",
    "happy",
    "happy",
    "happy",

    "sad",
    "sad",
    "sad",
    "sad",

    "angry",
    "angry",
    "angry",
    "angry",

    "anxious",
    "anxious",
    "anxious",
    "anxious",

    "neutral",
    "neutral",
    "neutral",
    "neutral"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

recommendations = {
    "happy": {
        "emoji": "😊",
        "advice": [
            "✨ Use this energy to learn something new",
            "📖 Journal your positive thoughts",
            "🏃 Go for a productive workout",
            "🎯 Work on your goals today"
        ],
        "quote": "Happiness grows when shared."
    },

    "sad": {
        "emoji": "😔",
        "advice": [
            "🎵 Listen to calming music",
            "📞 Talk to someone you trust",
            "🚶 Go for a short walk",
            "📝 Write your thoughts in a journal"
        ],
        "quote": "Bad days do not define your life."
    },

    "angry": {
        "emoji": "😠",
        "advice": [
            "🧘 Try deep breathing for 5 minutes",
            "🚶 Take a walk before reacting",
            "🎵 Listen to calming sounds",
            "📵 Stay away from stressful conversations"
        ],
        "quote": "Calmness is strength."
    },

    "anxious": {
        "emoji": "😰",
        "advice": [
            "🌿 Try grounding exercises",
            "🧘 Practice mindfulness",
            "📋 Make a simple plan for today",
            "💧 Drink water and slow down"
        ],
        "quote": "One step at a time is enough."
    },

    "neutral": {
        "emoji": "😐",
        "advice": [
            "🎨 Try a creative hobby",
            "📚 Read something interesting",
            "☕ Take a mindful break",
            "🎯 Set a small goal for today"
        ],
        "quote": "Small moments shape our days."
    }
}

st.title("😎 AI Mood Companion")

st.caption("Understand your mood and get personalized suggestions")

user_input = st.text_area(
    "How are you feeling today?",
    height=150
)

if st.button("Analyze Mood"):

    if user_input.strip() != "":

        user_vector = vectorizer.transform([user_input])

        prediction = model.predict(user_vector)[0]

        mood_data = recommendations[prediction]

        st.markdown(
            f"""
            <div class="mood-card">
                <h2>{mood_data['emoji']} Detected Mood: {prediction.capitalize()}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.subheader("🌱 Suggestions For You")

        for item in mood_data["advice"]:
            st.write(item)

        st.subheader("💭 Daily Quote")

        st.info(mood_data["quote"])

    else:
        st.warning("Please enter how you're feeling.")