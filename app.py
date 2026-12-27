
import streamlit as st
from rag_pipeline import ask_finbase

# Page configuration
st.set_page_config(
    page_title="FinBase AI Support",
    page_icon="🏦",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    color: #173b66;
    font-size: 36px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
}

.stChatMessage {
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    '<div class="title">🏦 FinBase AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent financial customer support assistant'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# Sidebar
with st.sidebar:

    st.title("About FinBase AI")

    st.write(
        "FinBase AI is a customer support assistant "
        "that answers questions using official FinBase "
        "policy documents."
    )

    st.divider()

    st.subheader("What can I help with?")

    st.write("💳 Credit Cards")
    st.write("💰 Personal Loans")
    st.write("🏦 Savings Accounts")
    st.write("📈 Fixed Deposits")
    st.write("💸 UPI & Payments")
    st.write("🔐 KYC & Security")

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "FinBase AI provides policy-based information. "
        "It cannot perform financial transactions."
    )


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Welcome message
if not st.session_state.messages:

    st.info(
        "Hello! Welcome to FinBase AI Support. "
        "Ask me anything about FinBase products, "
        "services, policies, or account-related queries."
    )


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Chat input
user_question = st.chat_input(
    "Ask your FinBase question here..."
)


# Process customer question
if user_question:

    # Display customer message
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("FinBase AI is searching policy documents..."):

            try:

                answer = ask_finbase(user_question)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                st.error(
                    "Sorry, something went wrong while "
                    "processing your question."
                )

                st.caption(str(error))


# Footer
st.markdown(
    '<div class="footer">'
    'Powered by Gemini AI | RAG | FAISS'
    '</div>',
    unsafe_allow_html=True
)
