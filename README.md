# News RAG - Indonesian News Q&A with Classification + Sentiment

Project: RAG-based Q&A system on Indonesian news articles, dengan komponen
text classification (fine-tuned IndoBERT) dan sentiment analysis (pre-trained).

## Arsitektur

```
User Query
   |
   v
[Classify Query]  --(kategori prediksi)--+
   |                                     |
   v                                     v
[Embed Query] -> [Vector Search] -> [Filter by Metadata: kategori + sentimen]
                                          |
                                          v
                                  [Aggregate Sentimen]
                                          |
                                          v
                                  [LLM Generate Answer]
                                          |
                                          v
                          Answer + Sources + Sentiment Summary
```

## Pipeline 1 Minggu

| Hari | Tugas | Notebook |
|------|-------|----------|
| 1 | Scrape Detik (~1250 artikel, 5 kategori) | `notebooks/01_scrape_detik.ipynb` |
| 2 | Preprocessing + Sentiment Analysis | `notebooks/02_preprocess_sentiment.ipynb` |
| 3 | Fine-tune IndoBERT (classification) | `notebooks/03_finetune_indobert.ipynb` |
| 4 | Chunking + Build ChromaDB | `notebooks/04_build_vector_index.ipynb` |
| 5 | RAG Pipeline end-to-end | `notebooks/05_rag_pipeline.ipynb` |
| 6 | Streamlit UI | `app.py` |
| 7 | Evaluasi + Slide + README | - |

## Setup

```bash
# 1. Buat virtual env
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

# 2. Install deps
pip install -r requirements.txt

# 3. Setup API key
cp .env.example .env
# Edit .env, isi GROQ_API_KEY atau GEMINI_API_KEY

# 4. Jalanin notebook satu per satu mulai dari 01_scrape_detik.ipynb
```

## Stack

- **Scraping:** requests + BeautifulSoup
- **Sentiment:** mdhugol/indonesia-bert-sentiment-classification (HuggingFace)
- **Classification:** IndoBERT (indobenchmark/indobert-base-p1) fine-tuned
- **Embedding:** sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- **Vector DB:** ChromaDB
- **LLM:** Groq (Llama 3) atau Google Gemini (free tier)
- **UI:** Streamlit

## Target Data

- 1250 artikel total (250 per kategori × 5 kategori)
- Kategori: news, finance, sport, inet (teknologi), health
- Setelah preprocessing: ~1000 artikel effective
- Setelah chunking: ~2500-4000 chunks
