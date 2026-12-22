<div align="center">

# Investor Relations Chatbot

Ask questions about a company's annual report and get answers grounded in the document, in **English or Japanese**.
A Retrieval-Augmented Generation (RAG) system built with FAISS, multilingual embeddings and Google Gemini.

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/RAG-4F46E5?style=for-the-badge" />
<img src="https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white" />
<img src="https://img.shields.io/badge/SentenceTransformers-F59E0B?style=for-the-badge&logo=huggingface&logoColor=black" />
<img src="https://img.shields.io/badge/Gemini_2.5_Flash-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" />
<img src="https://img.shields.io/badge/EN_%2F_JP-0D9488?style=for-the-badge" />

</div>

---

## How it works

```mermaid
flowchart LR
    A[PDF / TXT reports] --> B[Extract text]
    B --> C[Split into chunks]
    C --> D[Multilingual embeddings]
    D --> E[(FAISS index)]
    Q[Your question] --> F[Embed question]
    F --> E
    E --> G[Top 3 chunks]
    G --> H[Gemini 2.5 Flash]
    H --> I[Answer in your language]
```

1. **Ingest:** reads every PDF and TXT file in `data/` and extracts the text with pdfplumber.
2. **Chunk and embed:** splits the text into 500-character chunks and embeds them with `paraphrase-multilingual-MiniLM-L12-v2`, which places English and Japanese text in the same vector space.
3. **Index:** stores the vectors in a FAISS index for fast similarity search.
4. **Retrieve:** embeds your question and finds the 3 most relevant chunks.
5. **Answer:** detects whether you asked in English or Japanese, then sends the question and the chunks to Gemini 2.5 Flash with a prompt in the same language. Gemini answers only from that context.

## Features

| | |
|---|---|
| **Bilingual** | Ask in English or Japanese and get the answer in the same language |
| **Cross-lingual search** | A Japanese question can find English text, and the other way round |
| **Grounded answers** | Answers come from the retrieved report text, which reduces made-up numbers |
| **Any report** | Drop your own PDF or TXT files into `data/` |
| **Sample data** | Includes the Tata Motors Integrated Annual Report 2024-25 |

## Example

```
Bilingual Investor Relations Chatbot (EN / JP)
Type 'exit' to quit

You: What was the total revenue in FY 2024-25?
Bot: ...

You: 今年度の売上高はいくらですか？
Bot: ...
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
API=your_gemini_api_key
```

Run the chatbot:

```bash
python chatbot.py
```

## Project structure

```
investor-chatbot/
├── chatbot.py        # Chat loop: detect language, retrieve, ask Gemini
├── ingest.py         # Load PDF and TXT files from data/
├── embed_store.py    # Chunking, embeddings and FAISS index
├── retriever.py      # Top-k similarity search
├── gemini_client.py  # Gemini 2.5 Flash setup
├── language.py       # English / Japanese detection
├── data/             # Reports to search (sample: Tata Motors 2024-25)
└── requirements.txt
```

## Next steps

- Save the FAISS index to disk so it does not rebuild on every start
- Show sources (file and page) with each answer
- Add a web interface with Streamlit or FastAPI
- Use overlapping, sentence-aware chunks for better retrieval

---

<div align="center">

Built by **[Tarun Kayat](https://github.com/TarunKayat)**, AI Engineer · [tarunkayat100@gmail.com](mailto:tarunkayat100@gmail.com)

</div>
