"""
News Intelligence Assistant - Streamlit UI (Day 6)
===================================================
RAG berita Indonesia: tanya-jawab dengan retrieval + klasifikasi kategori + sentimen.

Cara jalanin (dari root project, di mana file ini berada):
    streamlit run app.py

Prasyarat:
    - chroma_db/                  (Day 4)
    - models/indobert_classifier/ (Day 3)
    - API key LLM (Gemini / Groq) -> dimasukin di sidebar
"""

import os
import time
from pathlib import Path
from collections import Counter

import streamlit as st
import pandas as pd

# ============================================================
# Konfigurasi
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "indobert_classifier"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "news_articles"
GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "llama-3.3-70b-versatile"

CATEGORIES = ["finance", "health", "inet", "news", "sport"]
SENTIMENTS = ["positif", "netral", "negatif"]

SYSTEM_PROMPT = (
    "Kamu asisten berita berbahasa Indonesia. Jawab pertanyaan HANYA berdasarkan konteks artikel "
    "yang diberikan di bawah. Jika informasinya tidak ada di konteks, katakan dengan jujur bahwa "
    "kamu tidak menemukannya dalam artikel yang tersedia - JANGAN mengarang. Jawab ringkas, jelas, "
    "dalam bahasa Indonesia, dan sebutkan nomor sumber yang kamu pakai (misal [1], [2])."
)

st.set_page_config(page_title="News Intelligence Assistant", page_icon="📰", layout="wide")


# ============================================================
# Load komponen (di-cache: cuma sekali walau UI di-refresh)
# ============================================================
@st.cache_resource(show_spinner="Loading vector DB...")
def load_collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION_NAME)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embed_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource(show_spinner="Loading classifier...")
def load_classifier():
    import torch
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("text-classification", model=str(CLASSIFIER_PATH),
                    tokenizer=str(CLASSIFIER_PATH), device=device,
                    truncation=True, max_length=256)


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key):
    from google import genai
    return genai.Client(api_key=api_key)


@st.cache_resource(show_spinner=False)
def get_groq_client(api_key):
    from groq import Groq
    return Groq(api_key=api_key)


# ============================================================
# Fungsi RAG (sama logikanya dengan Day 5)
# ============================================================
def generate(provider, api_key, system_prompt, user_prompt, temperature=0.3, max_retries=4):
    for attempt in range(max_retries):
        try:
            if provider == "gemini":
                from google.genai import types
                client = get_gemini_client(api_key)
                resp = client.models.generate_content(
                    model=GEMINI_MODEL, contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt, temperature=temperature))
                return resp.text
            else:
                client = get_groq_client(api_key)
                resp = client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[{"role": "system", "content": system_prompt},
                              {"role": "user", "content": user_prompt}],
                    temperature=temperature)
                return resp.choices[0].message.content
        except Exception as e:
            msg = str(e)
            if ("503" in msg or "UNAVAILABLE" in msg or "429" in msg) and attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise


def classify_query(clf, query):
    r = clf(query)[0]
    return r["label"], r["score"]


def retrieve(collection, embed_model, query, k=5, where=None):
    q_emb = embed_model.encode([query], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k * 4, where=where)
    seen, out = set(), []
    for i in range(len(res["ids"][0])):
        m = res["metadatas"][0][i]
        if m["article_id"] in seen:
            continue
        seen.add(m["article_id"])
        out.append({"text": res["documents"][0][i], "distance": res["distances"][0][i], **m})
        if len(out) >= k:
            break
    return out


def build_context(chunks):
    return "\n\n".join(
        f"[Sumber {i}] ({c['kategori']}/{c['sentiment']}) {c['judul']}\n{c['text']}"
        for i, c in enumerate(chunks, 1))


def rag_answer(query, provider, api_key, k=5, force_category="Auto",
               sentiment_filter="Semua", conf_threshold=0.5):
    collection = load_collection()
    embed_model = load_embed_model()
    clf = load_classifier()

    cat, cat_conf = classify_query(clf, query)

    conds, used = [], {}
    if force_category != "Auto":
        conds.append({"kategori": force_category}); used["kategori"] = f"{force_category} (manual)"
    elif cat_conf >= conf_threshold:
        conds.append({"kategori": cat}); used["kategori"] = cat
    if sentiment_filter != "Semua":
        conds.append({"sentiment": sentiment_filter}); used["sentiment"] = sentiment_filter
    where = conds[0] if len(conds) == 1 else ({"$and": conds} if conds else None)

    chunks = retrieve(collection, embed_model, query, k=k, where=where)
    if force_category == "Auto" and where is not None and len(chunks) < k:
        chunks = retrieve(collection, embed_model, query, k=k, where=None)
        used["fallback"] = "tanpa filter (hasil sedikit)"

    if not chunks:
        return {"answer": "Maaf, tidak ada artikel relevan yang ditemukan untuk pertanyaan ini.",
                "sources": [], "kategori_query": cat, "kategori_conf": cat_conf,
                "filter": used, "sentimen": {}}

    sent_summary = dict(Counter(c["sentiment"] for c in chunks))
    context = build_context(chunks)
    user_prompt = f"Konteks artikel:\n\n{context}\n\nPertanyaan: {query}\n\nJawaban:"
    answer = generate(provider, api_key, SYSTEM_PROMPT, user_prompt)

    return {"answer": answer,
            "sources": [{"judul": c["judul"], "kategori": c["kategori"], "sentiment": c["sentiment"],
                         "url": c["url"], "distance": round(c["distance"], 3)} for c in chunks],
            "kategori_query": cat, "kategori_conf": round(cat_conf, 2),
            "filter": used, "sentimen": sent_summary}


# ============================================================
# UI
# ============================================================
st.title("📰 News Intelligence Assistant")
st.caption("Tanya-jawab berita Indonesia berbasis RAG + klasifikasi kategori + analisis sentimen.")

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Pengaturan")
    provider = st.selectbox("LLM Provider", ["gemini", "groq"], index=0)
    key_env = "GEMINI_API_KEY" if provider == "gemini" else "GROQ_API_KEY"
    api_key = st.text_input(f"{provider.capitalize()} API Key", type="password",
                            value=os.environ.get(key_env, ""),
                            help="Gemini: aistudio.google.com/apikey · Groq: console.groq.com/keys")

    st.divider()
    st.subheader("🔎 Filter")
    force_category = st.selectbox("Kategori", ["Auto"] + CATEGORIES, index=0,
                                  help="Auto = ditentukan otomatis dari pertanyaan (classifier)")
    sentiment_filter = st.selectbox("Sentimen", ["Semua"] + SENTIMENTS, index=0)
    k = st.slider("Jumlah sumber (k)", 3, 10, 5)

    st.divider()
    st.caption("Komponen: IndoBERT classifier + sentiment (SmSA) · embedding multilingual MiniLM · "
               "ChromaDB · " + ("Gemini" if provider == "gemini" else "Groq Llama"))

# --- Input ---
query = st.text_input("Pertanyaan kamu:", placeholder="Contoh: Apa yang terjadi dengan IHSG belakangan ini?")
ask = st.button("Tanya", type="primary")

# Contoh pertanyaan cepat
st.caption("Coba: *Berita teknologi terbaru apa saja?* · *Kabar olahraga yang membanggakan?* · "
           "*Bagaimana sentimen berita kesehatan?*")

# --- Proses & tampilkan ---
if ask:
    if not query.strip():
        st.warning("Tulis pertanyaan dulu.")
    elif not api_key.strip():
        st.warning(f"Masukin {provider.capitalize()} API Key di sidebar dulu.")
    else:
        try:
            with st.spinner("Mencari artikel relevan & menyusun jawaban..."):
                out = rag_answer(query, provider, api_key, k=k,
                                 force_category=force_category, sentiment_filter=sentiment_filter)
        except Exception as e:
            st.error(f"Terjadi error saat memanggil LLM: {e}")
            st.stop()

        # Info routing
        st.info(
            f"**Kategori terdeteksi:** {out['kategori_query']} ({out['kategori_conf']}) · "
            f"**Filter dipakai:** {out['filter'] if out['filter'] else 'tidak ada'}")

        # Jawaban
        st.markdown("### 💬 Jawaban")
        st.markdown(out["answer"])

        # Layout: sentimen + sumber
        col_sent, col_src = st.columns([1, 2])

        with col_sent:
            st.markdown("### 📊 Sentimen Sumber")
            if out["sentimen"]:
                # urutkan konsisten
                data = {s: out["sentimen"].get(s, 0) for s in SENTIMENTS if out["sentimen"].get(s, 0)}
                cols = st.columns(len(data))
                for col, (s, n) in zip(cols, data.items()):
                    col.metric(s, n)
                chart_df = pd.DataFrame(
                    {"jumlah": [out["sentimen"].get(s, 0) for s in SENTIMENTS]},
                    index=SENTIMENTS)
                st.bar_chart(chart_df, height=200)
            else:
                st.write("-")

        with col_src:
            st.markdown(f"### 📰 Sumber ({len(out['sources'])})")
            for i, s in enumerate(out["sources"], 1):
                st.markdown(
                    f"**[{i}] [{s['judul']}]({s['url']})**  \n"
                    f"`{s['kategori']}` · `{s['sentiment']}` · jarak {s['distance']}")
