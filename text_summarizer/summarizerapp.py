
import streamlit as st

from summarizer import generate_summary


# Page configuration

st.set_page_config(
    page_title="Text Summarizer",
    page_icon="📝",
    layout="centered"
)


# Heading

st.title("📝 Text Summarization System")

st.write(
    "Enter your text and select a summarization method "
    "to generate a shorter summary."
)


# User input

text = st.text_area(
    "Enter your text here:",
    height=250,
    placeholder="Paste your paragraph or article here..."
)


# Select summarization method

method = st.selectbox(
    "Choose Summarization Method",
    ["TF-IDF", "TextRank", "T5"]
)


# Summary ratio

summary_ratio = st.slider(
    "Summary Ratio",
    min_value=0.1,
    max_value=0.8,
    value=0.3,
    step=0.1
)


# Generate button

if st.button("Generate Summary"):

    if text.strip() == "":
        st.warning("Please enter some text first.")

    else:

        try:

            with st.spinner("Generating summary..."):

                summary = generate_summary(
                    text,
                    method,
                    summary_ratio
                )

            st.subheader("Generated Summary")

            st.success(summary)

            # Display word count

            original_words = len(text.split())

            summary_words = len(summary.split())

            st.write("Original Word Count:", original_words)

            st.write("Summary Word Count:", summary_words)

            if original_words > 0:

                compression = (
                    summary_words / original_words
                ) * 100

                st.write(
                    "Compression Ratio:",
                    round(compression, 2),
                    "%"
                )

        except Exception as e:

            st.error(f"An error occurred: {e}")
