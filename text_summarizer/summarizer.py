
import numpy as np
import networkx as nx
import nltk
import torch

from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from transformers import T5Tokenizer, T5ForConditionalGeneration


# Download NLTK tokenizer data
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# 1. TF-IDF Extractive Summarizer

def tfidf_summarizer(stoken, summary_ratio=0.3):

    if len(stoken) <= 1:
        return " ".join(stoken)

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(stoken)

    sentence_scores = np.asarray(
        tfidf_matrix.sum(axis=1)
    ).flatten()

    sum_len = max(1, int(len(stoken) * summary_ratio))
    sum_len = min(sum_len, len(stoken))

    top_sent_indices = sentence_scores.argsort()[-sum_len:]

    top_sent_indices = sorted(top_sent_indices)

    summary = " ".join(
        stoken[i] for i in top_sent_indices
    )

    return summary


# 2. TextRank Extractive Summarizer

def textrank_summarizer(stoken, summary_ratio=0.3):

    if len(stoken) <= 1:
        return " ".join(stoken)

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(stoken)

    similarity_matrix = cosine_similarity(tfidf_matrix)

    graph = nx.from_numpy_array(similarity_matrix)

    scores = nx.pagerank(graph)

    sum_len = max(1, int(len(stoken) * summary_ratio))
    sum_len = min(sum_len, len(stoken))

    ranked_sentences = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    selected_sentences = sorted(
        ranked_sentences[:sum_len]
    )

    summary = " ".join(
        stoken[i] for i in selected_sentences
    )

    return summary


# 3. T5 Abstractive Summarizer

@torch.no_grad()
def t5_summarizer(text):

    tokenizer, model = load_t5_model()

    input_text = "summarize: " + text

    inputs = tokenizer.encode(
        input_text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    summary_ids = model.generate(
        inputs,
        max_new_tokens=60,
        min_length=5,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


# Load T5 only once

def load_t5_model():

    tokenizer = T5Tokenizer.from_pretrained("t5-small")

    model = T5ForConditionalGeneration.from_pretrained(
        "t5-small"
    )

    return tokenizer, model


# Main function to select summarization method

def generate_summary(text, method, summary_ratio=0.3):

    sentences = sent_tokenize(text)

    if method == "TF-IDF":
        return tfidf_summarizer(sentences, summary_ratio)

    elif method == "TextRank":
        return textrank_summarizer(sentences, summary_ratio)

    elif method == "T5":
        return t5_summarizer(text)

    return "Invalid summarization method"