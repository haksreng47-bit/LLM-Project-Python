# LLM Project: Local Fine-Tuned Model + RAG

A complete, no-AI-API-required pipeline: crawl data -> clean it -> build a
vector database -> fine-tune an open-source model -> chat with RAG.

## Quick summary

- **Default mode = local, zero API keys.** The base model (Qwen) and embedding
  model run on your own machine. Questions never leave your computer.
- **Local backend only.** The chatbot uses the local Qwen model and local
   sentence-transformer embeddings. No AI provider API key is required.

| Backend | API key? | Where does generation happen? |
|---|---|---|
| `local` | No | On your machine |

## Pipeline overview

```
01_crawl_data.py        -> data/raw_dataset.jsonl       (~100,000 docs: Wikipedia + news RSS)
02_preprocess_data.py   -> data/clean_dataset.jsonl      (deduped/cleaned docs, for RAG)
                         -> data/train_instructions.jsonl  (instruction pairs, for fine-tuning)
03_build_vector_db.py   -> vector_db/index.faiss + chunks.pkl
04_finetune_model.py    -> finetuned_adapter/             (LoRA weights, QLoRA fine-tune)
05_rag_inference.py     -> interactive terminal chat
06_chat.py              -> clean terminal chat (same logic, nicer output)
rag_chatbot.py          -> shared RagChatbot class used by steps 05 and 06
```

### How each step works

1. **`01_crawl_data.py`** -- Crawls Wikipedia (official API, CC-BY-SA)
   and public RSS feeds (BBC, CNN, Reuters, NPR). Writes raw JSONL.
   Set `OFFLINE_MODE=1` to skip crawling if you already have data.

2. **`02_preprocess_data.py`** -- Cleans text, deduplicates, and generates
   instruction/response pairs for fine-tuning.

3. **`03_build_vector_db.py`** -- Chunks documents, embeds them with
   `sentence-transformers/all-MiniLM-L6-v2`, and builds a FAISS index
   for fast similarity search.

4. **`04_finetune_model.py`** -- Fine-tunes the base model with LoRA/QLoRA
   (requires CUDA GPU). On CPU this script safely exits; step 5 still works
   with the base model.

5. **`05_rag_inference.py`** -- Loads the vector DB and model, then enters
   an interactive chat loop. Type `quit` or `exit` to stop.

6. **`06_chat.py`** -- Same chatbot with cleaner console output and
   graceful error handling. This is the recommended entry point for chatting.

7. **`rag_chatbot.py`** -- Contains `RagChatbot`, `LocalBackend`, and
   `XaiGrokBackend`. Both 05 and 06 import from here.

### Default model (local, no API key)

Base model: **Qwen/Qwen2.5-1.5B-Instruct**. Override with `BASE_MODEL_NAME`.

## How to run

### Prerequisites

- Python 3.10+
- Install dependencies:
  ```bash
   .venv\\Scripts\\python.exe -m pip install -r requirements.txt
  ```

### Full pipeline

```bash
.venv\\Scripts\\python.exe 01_crawl_data.py       # step 1: crawl data (slow, ~100k docs)
.venv\\Scripts\\python.exe 02_preprocess_data.py   # step 2: clean + create training pairs
.venv\\Scripts\\python.exe 03_build_vector_db.py   # step 3: build FAISS index
.venv\\Scripts\\python.exe 04_finetune_model.py    # step 4: LoRA fine-tune (needs GPU; safe to skip)
.venv\\Scripts\\python.exe 06_chat.py              # step 5/6: chat with the bot
```

For a quick test, lower `TARGET_DOCUMENT_COUNT` to `2000` in `config.py`
before running step 1.

### Chat with the local model (no API key needed)

```bash
.venv\\Scripts\\python.exe 06_chat.py
# or:
.venv\\Scripts\\python.exe 05_rag_inference.py
```

In VS Code, select the interpreter ending with `.venv\\Scripts\\python.exe`.
Do not launch this project with the global `python` command.

### Environment variables reference

| Variable | Default | Description |
|---|---|---|
| `BASE_MODEL_NAME` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face model for local backend |
| `OFFLINE_MODE` | `0` | Skip web crawling in step 1 |
| `TARGET_DOCUMENT_COUNT` | `100000` | Number of articles to crawl |

## Safety & correctness notes

- **No AI API keys**: retrieval + generation all run locally. Only the
   crawler and one-time model weight download need internet.
- **RAG reduces but does not eliminate hallucination**: the system prompt
  instructs the model to say when it doesn't know, but you should still
  verify important answers (medical, legal, financial).
- **Attribution**: sources are printed after each answer so users can verify
  claims against the original Wikipedia/news articles.
