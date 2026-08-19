import streamlit as st

from qa_engine import answer_question


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="QA & Chatbot System",
    page_icon="🤖",
    layout="wide"
)


# ---------------------------------------------------------
# TITLE
# ---------------------------------------------------------

st.title("🤖 QA and Chatbot System")

st.write(
    """
    This prototype combines Information Retrieval, factoid
    question answering, a structured knowledge base, and
    simple dialogue management.
    """
)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.header("System Features")

    st.write("✅ Information Retrieval")

    st.write("✅ Factoid Answer Extraction")

    st.write("✅ Knowledge Base QA")

    st.write("✅ Dialogue Management")

    st.write("✅ Passage Retrieval")

    st.write("✅ Evaluation")

    st.divider()

    st.subheader("Example Questions")

    st.write("• Who created Python?")

    st.write("• When was Python released?")

    st.write("• What is NLP?")

    st.write("• What does NLTK stand for?")

    st.write("• What is information retrieval?")

    st.write("• What is Rasa?")


# ---------------------------------------------------------
# DISPLAY CHAT HISTORY
# ---------------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])


# ---------------------------------------------------------
# USER INPUT
# ---------------------------------------------------------

question = st.chat_input(
    "Ask a question..."
)


if question:

    # Add user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.write(question)

    # Get answer
    result = answer_question(
        question,
        st.session_state.messages
    )

    answer = result["answer"]

    # Add assistant message
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    with st.chat_message("assistant"):

        st.write(answer)

        # -------------------------------------------------
        # SHOW RETRIEVED PASSAGES
        # -------------------------------------------------

        with st.expander("📚 Retrieved Passages"):

            for i, passage in enumerate(
                result["passages"],
                start=1
            ):

                st.write(
                    f"**Passage {i}**"
                )

                st.write(
                    passage["document"]
                )

                st.write(
                    f"Relevance score: "
                    f"{passage['score']:.4f}"
                )


# ---------------------------------------------------------
# CLEAR CHAT
# ---------------------------------------------------------

if st.button("Clear Conversation"):

    st.session_state.messages = []

    st.rerun()