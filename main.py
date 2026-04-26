import streamlit as st
from langchain_helper import get_qa_chain, create_vector_db

st.set_page_config(page_title="Codebasics FAQ Assistant", page_icon="🌱")
st.title("Codebasics FAQ Assistant 🌱")

# 1. Sidebar/Button to process the CSV
if st.button("Build Knowledge Base"):
    with st.spinner("Crunching the CSV data... Please wait."):
        try:
            create_vector_db()
            st.success("Knowledge base is ready! You can now ask questions.")
        except Exception as e:
            st.error(f"An error occurred while building the database: {e}")

# 2. Input field for the user
question = st.text_input("Ask a question about Codebasics courses:")

if question:
    try:
        # Load the chain and get response
        chain = get_qa_chain()
        response = chain.invoke({"query": question})
        
        st.header("Answer")
        st.write(response["result"])
    except Exception as e:
        st.error("The Knowledge Base isn't ready. Please click 'Build Knowledge Base' first.")
        st.info(f"Error details: {e}")