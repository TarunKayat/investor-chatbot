<div align="center">

# Investor Relations Chatbot

Ask questions about a company's annual report and get answers **grounded in the document, with page references**, in **English or Japanese**.
A Retrieval-Augmented Generation (RAG) system built with FAISS, multilingual embeddings and Google Gemini.

<img src="https://github.com/TarunKayat/investor-chatbot/actions/workflows/tests.yml/badge.svg" />
<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/RAG-4F46E5?style=for-the-badge" />
<img src="https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white" />
<img src="https://img.shields.io/badge/SentenceTransformers-F59E0B?style=for-the-badge&logo=huggingface&logoColor=black" />
<img src="https://img.shields.io/badge/Google_Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" />
<img src="https://img.shields.io/badge/EN_%2F_JP-0D9488?style=for-the-badge" />

</div>

---

## How it works

```mermaid
flowchart LR
    A[PDF / TXT reports] --> B[Extract text per page]
    B --> C[Overlapping chunks]
    C --> D[Multilingual embeddings]
    D --> E[(FAISS index<br/>saved to disk)]
    Q[Your question] --> T{Japanese?}
    T -- yes --> TR[Also translate to English]
    T -- no --> F
    TR --> F[Embed question]
    F --> E
    E --> G[Top 5 chunks with page numbers]
    G --> H[Gemini]
    H --> I[Answer with citations]
```

1. **Ingest:** reads every PDF and TXT file in `data/` page by page with PyMuPDF. Corrupt, password-protected and scanned (no text) files are skipped with a warning instead of crashing.
2. **Chunk:** splits each page into overlapping chunks that end at sentence or word boundaries. Chunks are sized to fit the embedding model: about 400 characters for English and 150 for Japanese.
3. **Embed and index:** embeds the chunks with `paraphrase-multilingual-MiniLM-L12-v2`, which places English and Japanese text in the same vector space, and stores them in a FAISS cosine-similarity index.
4. **Cache:** the index is saved to `.index/` and reused until the documents or settings change, so only the first run is slow.
5. **Retrieve:** embeds the question and finds the 5 most similar chunks. A Japanese question is also translated to English and searched again, because the reports are mostly in English and this finds financial terms that cross-language search alone misses.
6. **Answer:** Gemini answers only from the numbered excerpts, in the language of the question, quotes figures exactly, and cites the excerpt for each fact. The sources (file and page) are printed under every answer.

## Features

| | |
|---|---|
| **Bilingual** | Ask in English or Japanese and get the answer in the same language |
| **Cited answers** | Every answer lists its sources, such as `report.pdf p.249` |
| **No guessing** | If the report does not contain the answer, the bot says so |
| **Fast restarts** | The index is cached on disk and rebuilt only when your documents change |
| **Resilient** | Retries temporary Gemini errors and shows clear messages for a missing or invalid key, quota limits and network problems |
| **Any report** | Drop your own PDF or TXT files into `data/` |
| **Tested** | 35 automated tests for chunking, indexing, retrieval, error handling and the Gemini client, run on every push |

## Example (illustrative)

```
Investor Relations Chatbot (English / 日本語)
Ask a question about the reports. Type 'exit' to quit.

You: How many vehicles did Jaguar Land Rover sell?
Bot: ... [1]
Sources: tata-motor-IAR-2024-25.pdf p.249, tata-motor-IAR-2024-25.pdf p.247

You: 連結売上高はいくらですか？
Bot: ... [1]
Sources: tata-motor-IAR-2024-25.pdf p.303
```

## Quick start

```bash
git clone https://github.com/TarunKayat/investor-chatbot.git
cd investor-chatbot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with your [Gemini API key](https://aistudio.google.com/apikey):

```
GEMINI_API_KEY=your_gemini_api_key
```

Run the chatbot:

```bash
python chatbot.py
```

The first run reads the report and builds the index. For the 590-page sample report this took about 7 minutes on a laptop CPU. After that, startup is instant.

| Option | What it does |
|---|---|
| `--rebuild` | Rebuild the index even if the documents did not change |
| `--data FOLDER` | Use a different folder of reports |
| `--top-k N` | Send N excerpts to Gemini (default 5) |

Settings can also be set in `.env`: `GEMINI_MODEL` (default `gemini-flash-latest`), `DATA_DIR`, `INDEX_DIR`, `TOP_K`.

## Project structure

```
investor-chatbot/
├── chatbot.py        # Command line chat: search, prompt, answer, sources
├── ingest.py         # Read PDF and TXT files page by page
├── embed_store.py    # Chunking, embeddings and the cached FAISS index
├── retriever.py      # Top-k similarity search
├── gemini_client.py  # Gemini client with retries and clear errors
├── language.py       # English / Japanese detection
├── config.py         # Settings
├── tests/            # Automated tests
├── data/             # Reports to search (sample: Tata Motors 2024-25)
└── requirements.txt
```

Run the tests with `pip install -r requirements-dev.txt && pytest`.

## Limits

- Scanned PDFs without a text layer are skipped, because there is no OCR.
- Answers are only as good as the retrieved excerpts. Tables can be split across chunks.
- The bot answers from the documents you provide and gives no financial advice.

## Next steps

- Add a web interface with Streamlit or FastAPI
- Add OCR for scanned reports
- Rerank retrieved chunks for better precision
- Evaluate retrieval on a set of questions with known answers

---

<div align="center">

Built by **[Tarun Kayat](https://github.com/TarunKayat)**, AI Engineer · [tarunkayat100@gmail.com](mailto:tarunkayat100@gmail.com)

</div>
