import streamlit as st
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
from groq import Groq
from dotenv import load_dotenv

# load_dotenv() reads a local .env file. On Hugging Face Spaces, Secrets
# are injected directly as environment variables, so this is a no-op there.
load_dotenv()

st.set_page_config(page_title="Website Chatbot", page_icon="🌐", layout="wide")
st.title("Website Chatbot")
st.caption("Enter a website URL, crawl a few pages, then ask questions about it")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PortfolioBot/1.0)"}


# ---------------------------------------------------------------------
# Crawler — fetches internal pages, strips boilerplate, respects robots.txt
# ---------------------------------------------------------------------
def get_robot_parser(start_url):
    parsed = urlparse(start_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    try:
        rp.set_url(robots_url)
        rp.read()
        return rp
    except Exception:
        return None


def is_same_domain(base_url, link):
    return urlparse(base_url).netloc == urlparse(link).netloc


def crawl_site(start_url, max_pages=10):
    rp = get_robot_parser(start_url)
    visited, to_visit, pages = set(), [start_url], []

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        if rp and not rp.can_fetch(HEADERS["User-Agent"], url):
            visited.add(url)
            continue  # robots.txt disallows this page

        try:
            resp = requests.get(url, headers=HEADERS, timeout=8)
            resp.raise_for_status()
        except Exception:
            visited.add(url)
            continue

        visited.add(url)
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = " ".join(soup.get_text(separator=" ").split())
        if text:
            pages.append({"url": url, "text": text})

        for a in soup.find_all("a", href=True):
            link = urljoin(url, a["href"]).split("#")[0]
            if is_same_domain(start_url, link) and link not in visited:
                to_visit.append(link)

    return pages


# ---------------------------------------------------------------------
# Chunk + embed + index
# ---------------------------------------------------------------------
def chunk_pages(pages, chunk_size=1000, overlap=150):
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append({"text": text[start:end], "source": p["url"]})
            start = end - overlap
    return chunks


def build_index(chunks, embed_model):
    texts = [c["text"] for c in chunks]
    embeddings = embed_model.encode(
        texts, batch_size=32, show_progress_bar=False
    ).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index


# ---------------------------------------------------------------------
# Retrieval-augmented answer via Groq
# ---------------------------------------------------------------------
def answer_question(question, chunks, index, embed_model, groq_client, history):
    q_emb = embed_model.encode([question]).astype("float32")
    k = min(4, len(chunks))
    _, idx = index.search(q_emb, k=k)
    retrieved = [chunks[i] for i in idx[0]]

    context = "\n\n".join(f"[{r['source']}]: {r['text']}" for r in retrieved)
    recent = "".join(
        f"Q: {t['question']}\nA: {t['answer']}\n" for t in history[-3:]
    )

    prompt = f"""Answer using ONLY the context below, scraped from a website.
Keep it to 2-4 sentences. Mention which page (URL) the info came from.
If it's not in the context, say so.

Previous conversation:
{recent}

Context:
{context}

Question: {question}

Concise answer:"""

    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=300,
    )
    return resp.choices[0].message.content, retrieved


# ---------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------
@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_groq():
    return Groq(api_key=GROQ_API_KEY)


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
defaults = {
    "chunks": [],
    "index": None,
    "crawled_url": None,
    "chat_history": [],
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

embed_model = load_embed_model()

# ---------------------------------------------------------------------
# Sidebar — crawl controls
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("Crawl a website")
    url = st.text_input("Website URL", placeholder="https://example.com")
    max_pages = st.slider("Max pages to crawl", 1, 30, 10)

    if st.button("Crawl & Index") and url:
        with st.spinner(f"Crawling up to {max_pages} pages..."):
            pages = crawl_site(url, max_pages=max_pages)
            chunks = chunk_pages(pages)
            if chunks:
                st.session_state.chunks = chunks
                st.session_state.index = build_index(chunks, embed_model)
                st.session_state.crawled_url = url
                st.session_state.chat_history = []
                st.success(f"Indexed {len(pages)} pages, {len(chunks)} chunks")
            else:
                st.error("No text could be extracted. Check the URL.")

    if st.session_state.crawled_url:
        st.markdown(f"**Currently indexed:** {st.session_state.crawled_url}")

    if st.button("Clear everything"):
        st.session_state.chunks = []
        st.session_state.index = None
        st.session_state.crawled_url = None
        st.session_state.chat_history = []
        st.rerun()

# ---------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------
if not GROQ_API_KEY:
    st.warning(
        "GROQ_API_KEY not found. Add it to a local .env file, or to "
        "Space Settings → Variables and secrets if deployed on Hugging Face."
    )
elif st.session_state.index is None:
    st.info("Enter a URL in the sidebar and click Crawl & Index to start.")
else:
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            with st.expander("Sources"):
                for s in turn["sources"]:
                    st.markdown(f"- {s['source']}")

    question = st.chat_input("Ask something about this website...")
    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                client = load_groq()
                answer, sources = answer_question(
                    question,
                    st.session_state.chunks,
                    st.session_state.index,
                    embed_model,
                    client,
                    st.session_state.chat_history,
                )
            st.write(answer)
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"- {s['source']}")

        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
            "sources": sources,
        })