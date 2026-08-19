import re

from qa_engine import answer_question


# ---------------------------------------------------------
# NORMALIZE TEXT
# ---------------------------------------------------------

def normalize(text):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        "",
        text
    )

    text = " ".join(
        text.split()
    )

    return text


# ---------------------------------------------------------
# EXACT MATCH
# ---------------------------------------------------------

def exact_match(predicted, expected):

    return int(
        normalize(predicted)
        == normalize(expected)
    )


# ---------------------------------------------------------
# TOKEN F1
# ---------------------------------------------------------

def f1_score(predicted, expected):

    predicted_tokens = normalize(
        predicted
    ).split()

    expected_tokens = normalize(
        expected
    ).split()

    if not predicted_tokens or not expected_tokens:
        return 0.0

    common = set(predicted_tokens) & set(
        expected_tokens
    )

    if not common:
        return 0.0

    precision = len(common) / len(
        predicted_tokens
    )

    recall = len(common) / len(
        expected_tokens
    )

    return (
        2 * precision * recall
        / (precision + recall)
    )


# ---------------------------------------------------------
# TEST DATA
# ---------------------------------------------------------

TEST_DATA = [

    {
        "question": "Who created Python?",
        "answer": "Guido van Rossum"
    },

    {
        "question": "When was Python released?",
        "answer": "1991"
    },

    {
        "question": "What does NLTK stand for?",
        "answer": "Natural Language Toolkit"
    },

    {
        "question": "What is information retrieval?",
        "answer": "Information Retrieval is the process of finding relevant information from a large collection of documents."
    },

    {
        "question": "Who created Rasa?",
        "answer": "Rasa"
    },

    {
        "question": "What is spaCy?",
        "answer": "spaCy is an open-source software library for advanced natural language processing in Python."
    }
]


# ---------------------------------------------------------
# RUN EVALUATION
# ---------------------------------------------------------

def evaluate():

    total_em = 0
    total_f1 = 0

    print("\n")
    print("=" * 70)
    print("QA SYSTEM EVALUATION")
    print("=" * 70)

    for item in TEST_DATA:

        question = item["question"]

        expected = item["answer"]

        result = answer_question(question)

        predicted = result["answer"]

        em = exact_match(
            predicted,
            expected
        )

        f1 = f1_score(
            predicted,
            expected
        )

        total_em += em

        total_f1 += f1

        print("\nQuestion:")
        print(question)

        print("\nExpected:")
        print(expected)

        print("\nPredicted:")
        print(predicted)

        print(
            f"\nExact Match: {em}"
        )

        print(
            f"F1 Score: {f1:.2f}"
        )

        print("-" * 70)

    count = len(TEST_DATA)

    print("\n")
    print("=" * 70)

    print(
        f"Average Exact Match: "
        f"{total_em / count:.2f}"
    )

    print(
        f"Average F1 Score: "
        f"{total_f1 / count:.2f}"
    )

    print("=" * 70)


if __name__ == "__main__":

    evaluate()