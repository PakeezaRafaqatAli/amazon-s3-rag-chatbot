import streamlit as st
import numpy as np
import requests
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from google import genai

st.title("RAG Chatbot")
st.write("Upload a PDF or add a website link, then ask questions from it.")

default_chunks = [
    "Amazon S3 is an object storage service by AWS. It stores data as objects inside buckets.",
    "A bucket is a container for objects in S3. Bucket names must be globally unique.",
    "One object in S3 can be up to 5 TB in size. Objects larger than 5 GB need multipart upload.",
    "S3 Standard storage class is for frequently accessed data and gives high durability and availability.",
    "S3 Standard-IA is for infrequently accessed data. Storage is cheaper but retrieval costs money.",
    "S3 Glacier is for archive and old records that are rarely accessed. Retrieval can take minutes to hours.",
    "S3 versioning keeps multiple versions of an object, so deleted or overwritten files can be recovered.",
    "S3 objects are identified by a key, which is the full name or path of the object inside the bucket.",
    "S3 provides 11 nines of durability, which means data loss is extremely unlikely.",
    "Access to S3 can be controlled with bucket policies and IAM policies.",
    "S3 static website hosting can host a simple website directly from a bucket.",
    "Multipart upload splits a large file into parts and uploads them in parallel for speed and reliability.",
]

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

def embed(text):
    result = client.models.embed_content(model="gemini-embedding-001", contents=text)
    return np.array(result.embeddings[0].values)

def make_chunks(text):
    words = text.split()
    return [" ".join(words[i:i+120]) for i in range(0, len(words), 100) if len(words[i:i+120]) > 20]

def read_pdf(file):
    reader = PdfReader(file)
    return "\n".join((page.extract_text() or "") for page in reader.pages)

def crawl_website(start_url, max_pages=25):
    domain = urlparse(start_url).netloc
    to_visit = [start_url]
    visited = set()
    all_text = []
    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        visited.add(url)
        try:
            page = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if "text/html" not in page.headers.get("Content-Type", ""):
                continue
            soup = BeautifulSoup(page.text, "html.parser")
            all_text.append(soup.get_text(separator=" "))
            for link in soup.find_all("a", href=True):
                full = urljoin(url, link["href"]).split("#")[0]
                if urlparse(full).netloc == domain and full not in visited:
                    to_visit.append(full)
        except Exception:
            continue
    return "\n".join(all_text), len(visited)

st.sidebar.header("Knowledge Base")
uploaded = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])
url = st.sidebar.text_input("Or paste a website link")

if "chunks" not in st.session_state:
    st.session_state.chunks = default_chunks
    st.session_state.vectors = np.array([embed(c) for c in default_chunks])
    st.session_state.source = "Amazon S3 notes"

if st.sidebar.button("Load into knowledge base"):
    try:
        if uploaded is not None:
            text = read_pdf(uploaded)
            name = uploaded.name
        elif url:
            with st.spinner("Reading the website pages, please wait..."):
                text, pages = crawl_website(url)
            name = f"{url} ({pages} pages)"
        else:
            text = ""
            name = ""
        new_chunks = make_chunks(text)
        if new_chunks:
            with st.spinner("Building knowledge base..."):
                st.session_state.vectors = np.array([embed(c) for c in new_chunks])
            st.session_state.chunks = new_chunks
            st.session_state.source = name
            st.sidebar.success(f"Loaded {len(new_chunks)} chunks from {name}")
        else:
            st.sidebar.error("No readable text found. Try another PDF or link.")
    except Exception as e:
        st.sidebar.error(f"Could not load it: {e}")

st.caption(f"Current knowledge base: {st.session_state.source}")

def answer_question(q):
    chunks = st.session_state.chunks
    vectors = st.session_state.vectors
    qv = embed(q)
    scores = vectors @ qv / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(qv))
    best = "\n".join(chunks[i] for i in scores.argsort()[-3:][::-1])
    ans = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Answer only from this information, in English. If the answer is not in the information, say: This is not in the knowledge base.\n{best}\n\nQuestion: {q}",
    )
    return ans.text

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

question = st.chat_input("Type your question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)
    answer = answer_question(question)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.chat_message("assistant").write(answer)
