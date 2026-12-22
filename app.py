import streamlit as st
import numpy as np
from google import genai

st.title("Amazon S3 RAG Chatbot")
st.write("Amazon S3 ki notes ke bare mein sawal poocho")

# Knowledge base: Amazon S3 notes
chunks = [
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
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return np.array(result.embeddings[0].values)

@st.cache_data
def build_vectors():
    return np.array([embed(c) for c in chunks])

vectors = build_vectors()

def jawab_do(q):
    qv = embed(q)
    scores = vectors @ qv / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(qv))
    best = "\n".join(chunks[i] for i in scores.argsort()[-3:][::-1])
    ans = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Sirf is maloomat se jawab do. Agar jawab maloomat mein nahi hai to keh do ke notes mein nahi hai:\n{best}\n\nSawal: {q}",
    )
    return ans.text

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

question = st.chat_input("Apna sawal likho, jese: What is Amazon S3?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    st.chat_message("user").write(question)
    answer = jawab_do(question)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.chat_message("assistant").write(answer)
