import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------
# DOCUMENT COLLECTION
# ---------------------------------------------------------

DOCUMENTS = [
    """
    Python is a high-level programming language created by Guido van Rossum.
    Python was first released in 1991. It is widely used for web development,
    data science, artificial intelligence, machine learning, and automation.
    Python has a simple and readable syntax.
    """,

    """
    Natural Language Processing, commonly called NLP, is a field of artificial
    intelligence that focuses on enabling computers to understand and process
    human language. NLP is used in chatbots, machine translation, sentiment
    analysis, question answering, and text classification.
    """,

    """
    Information Retrieval is the process of finding relevant information from
    a large collection of documents. Search engines are a common example of
    information retrieval systems. Retrieval systems commonly rank documents
    according to their relevance to a query.
    """,

    """
    A chatbot is a computer program designed to communicate with users through
    natural language. Chatbots can use rules, information retrieval,
    knowledge bases, machine learning, or large language models.
    """,

    """
    NLTK stands for Natural Language Toolkit. It is a Python library that
    provides tools for working with human language data. NLTK supports
    tokenization, stemming, tagging, parsing, classification, and other
    natural language processing tasks.
    """,

    """
    spaCy is an open-source software library for advanced natural language
    processing in Python. It provides tokenization, named entity recognition,
    part-of-speech tagging, dependency parsing, and text classification.
    """,

    """
    Rasa is an open-source framework for building conversational AI assistants.
    It provides tools for dialogue management, intent recognition, entity
    extraction, and conversation handling.
    """,

    """
    Streamlit is an open-source Python framework used to build interactive
    data applications and machine learning applications. It allows developers
    to create web interfaces using Python.
    """
]


# ---------------------------------------------------------
# LOAD KNOWLEDGE BASE
# ---------------------------------------------------------

with open("knowledge_base.json", "r", encoding="utf-8") as file:
    KNOWLEDGE_BASE = json.load(file)


# ---------------------------------------------------------
# TF-IDF INFORMATION RETRIEVAL
# ---------------------------------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english"
)

document_vectors = vectorizer.fit_transform(DOCUMENTS)


def retrieve_passages(question, top_k=3):
    """
    Retrieve the most relevant documents for a question.
    """

    question_vector = vectorizer.transform([question])

    similarities = cosine_similarity(
        question_vector,
        document_vectors
    ).flatten()

    ranked_indexes = similarities.argsort()[::-1]

    results = []

    for index in ranked_indexes[:top_k]:

        results.append({
            "document": DOCUMENTS[index].strip(),
            "score": float(similarities[index])
        })

    return results


# ---------------------------------------------------------
# KNOWLEDGE BASE SEARCH
# ---------------------------------------------------------

def query_knowledge_base(question):
    """
    Search the structured knowledge base.
    """

    question_lower = question.lower()

    # Find entity
    entity = None

    for key in KNOWLEDGE_BASE.keys():

        if key.lower() in question_lower:

            entity = key
            break

    if entity is None:
        return None

    data = KNOWLEDGE_BASE[entity]

    # Creator questions
    if (
        "creator" in question_lower
        or "created" in question_lower
        or "developed" in question_lower
        or "invented" in question_lower
        or "who made" in question_lower
    ):
        return f"{entity.title()} was created by {data['creator']}."

    # Year questions
    if (
        "year" in question_lower
        or "when" in question_lower
        or "released" in question_lower
        or "release" in question_lower
    ):
        return f"{entity.title()} was introduced/released around {data['year']}."

    # Type/category questions
    if (
        "what is" in question_lower
        or "type" in question_lower
        or "category" in question_lower
    ):
        return f"{entity.title()} is a {data['type']}."

    return None


# ---------------------------------------------------------
# FACTOID EXTRACTION
# ---------------------------------------------------------

def extract_factoid(question, passage):
    """
    Extract a simple factoid answer from a retrieved passage.
    """

    question_lower = question.lower()

    # -----------------------------------------------------
    # WHO QUESTIONS
    # -----------------------------------------------------

    if (
        question_lower.startswith("who")
        or "who created" in question_lower
        or "who developed" in question_lower
    ):

        patterns = [
            r"created by ([^.]+)",
            r"developed by ([^.]+)",
            r"designed by ([^.]+)"
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                passage,
                re.IGNORECASE
            )

            if match:
                return match.group(1).strip()

    # -----------------------------------------------------
    # WHEN / YEAR QUESTIONS
    # -----------------------------------------------------

    if (
        question_lower.startswith("when")
        or "what year" in question_lower
        or "which year" in question_lower
    ):

        years = re.findall(
            r"\b(?:19|20)\d{2}\b",
            passage
        )

        if years:
            return years[0]

    # -----------------------------------------------------
    # WHAT DOES X STAND FOR
    # -----------------------------------------------------

    match = re.search(
        r"([A-Z][A-Za-z]+)\s+stands for\s+([A-Za-z ]+)",
        passage
    )

    if match and (
        "stand for" in question_lower
        or "stands for" in question_lower
    ):
        return match.group(2).strip()

    # -----------------------------------------------------
    # DEFINITION
    # -----------------------------------------------------

    if (
        question_lower.startswith("what is")
        or question_lower.startswith("what are")
    ):

        sentences = re.split(
            r"(?<=[.!?])\s+",
            passage
        )

        for sentence in sentences:

            if len(sentence.split()) > 5:
                return sentence.strip()

    return None


# ---------------------------------------------------------
# DIALOGUE MANAGEMENT
# ---------------------------------------------------------

def dialogue_response(question, history=None):

    if history is None:
        history = []

    question_lower = question.lower().strip()

    # Greeting
    greetings = [
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening"
    ]

    if question_lower in greetings:

        return (
            "Hello! I am a QA chatbot. "
            "You can ask me questions about Python, NLP, "
            "information retrieval, chatbots, NLTK, spaCy, Rasa, "
            "or Streamlit."
        )

    # Thanks
    if (
        "thank you" in question_lower
        or "thanks" in question_lower
    ):

        return "You're welcome!"

    # Goodbye
    if (
        question_lower == "bye"
        or "goodbye" in question_lower
    ):

        return "Goodbye! Have a great day."

    # How are you?
    if "how are you" in question_lower:

        return "I am doing well. How can I help you?"

    # -----------------------------------------------------
    # KNOWLEDGE BASE FIRST
    # -----------------------------------------------------

    kb_answer = query_knowledge_base(question)

    if kb_answer:

        return kb_answer

    # -----------------------------------------------------
    # RETRIEVAL
    # -----------------------------------------------------

    retrieved = retrieve_passages(
        question,
        top_k=3
    )

    if not retrieved:
        return "I could not find an answer."

    best_passage = retrieved[0]

    # Very low relevance
    if best_passage["score"] < 0.05:

        return (
            "I could not find enough relevant information "
            "to answer that question."
        )

    # -----------------------------------------------------
    # FACTOID EXTRACTION
    # -----------------------------------------------------

    answer = extract_factoid(
        question,
        best_passage["document"]
    )

    if answer:

        return answer

    # -----------------------------------------------------
    # FALLBACK
    # -----------------------------------------------------

    return best_passage["document"]


# ---------------------------------------------------------
# COMPLETE QA FUNCTION
# ---------------------------------------------------------

def answer_question(question, history=None):

    response = dialogue_response(
        question,
        history
    )

    retrieved = retrieve_passages(
        question,
        top_k=3
    )

    return {
        "answer": response,
        "passages": retrieved
    }