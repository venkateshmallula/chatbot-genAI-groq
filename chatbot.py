from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq

# load the env
load_dotenv()

# streamlit page configuration

st.set_page_config(
    page_title="💬 Gen Ai ChatBot",
    page_icon="🤖",
    layout="centered",
)

st.title("Generative AI ChatBot...🤖")

# Initiate the chat history
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# show chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"], unsafe_allow_html=True)

# LLM initiate

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.0,
)

# User Input

user_prompt = st.chat_input("Ask ChatBot...")

if user_prompt:
    st.chat_message("user").markdown(user_prompt, unsafe_allow_html=True)
    st.session_state.chat_history.append({"role": "user", "content": user_prompt})

    # Stream the llm response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        # Use stream method instead of invoke
        for chunk in llm.stream(
                input=[{"role": "system", "content": "You are a helpful assistant"}, *st.session_state.chat_history]
        ):
            full_response += chunk.content
            message_placeholder.markdown(full_response + "▌", unsafe_allow_html=True)

        # Display final response without cursor
        message_placeholder.markdown(full_response, unsafe_allow_html=True)

    st.session_state.chat_history.append({"role": "assistant", "content": full_response})