
import os
import pickle

import faiss
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

import config

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using the "
    "provided context when relevant. If the context does not contain the "
    "answer, say so honestly instead of making something up."
)


def build_context(retrieved_chunks):
    return "\n\n".join(
        f"[Source: {c['title']}]\n{c['text']}" for c in retrieved_chunks
    )

class LocalBackend:
    def __init__(self):
        print(f"Loading base model: {config.BASE_MODEL_NAME}")
        self.tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_NAME)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if device == "cpu":
            print("CUDA not available. Loading model on CPU (slower, works for testing).")

        base_model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_NAME,
            dtype=dtype,
            device_map=None if device == "cpu" else "auto",
        )
        if device == "cpu":
            base_model = base_model.to(device)

        adapter_config = os.path.join(config.ADAPTER_OUTPUT_DIR, "adapter_config.json")
        if os.path.isfile(adapter_config):
            print(f"Loading fine-tuned LoRA adapter from {config.ADAPTER_OUTPUT_DIR}")
            self.model = PeftModel.from_pretrained(base_model, config.ADAPTER_OUTPUT_DIR)
            print("  Adapter loaded successfully.")
        else:
            print("No compatible fine-tuned adapter found. Using the local base model.")
            self.model = base_model

        self.model.eval()

    def generate(self, question, retrieved_chunks, max_new_tokens=400):
        context = build_context(retrieved_chunks)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=min(self.tokenizer.model_max_length, 4096),
        ).to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = self.tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return generated.strip()


class RagChatbot:
    def __init__(self):
        print("Loading vector database...")
        missing_files = [
            path
            for path in (config.FAISS_INDEX_PATH, config.CHUNKS_METADATA_PATH)
            if not os.path.isfile(path)
        ]
        if missing_files:
            missing = ", ".join(missing_files)
            raise FileNotFoundError(
                f"Vector database is incomplete. Missing: {missing}. "
                "Run 02_preprocess_data.py and 03_build_vector_db.py first."
            )

        self.index = faiss.read_index(config.FAISS_INDEX_PATH)
        with open(config.CHUNKS_METADATA_PATH, "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.metadata = data["metadata"]

        print(f"Loading embedding model: {config.EMBEDDING_MODEL_NAME}")
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

        self.backend = self._resolve_backend()

    def _resolve_backend(self):
        return LocalBackend()

    @property
    def backend_name(self):
        return "local"

    def retrieve(self, query, top_k=None):
        top_k = top_k or config.TOP_K_RETRIEVED_CHUNKS
        query_vec = self.embedder.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        scores, indices = self.index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                {
                    "text": self.chunks[idx],
                    "title": self.metadata[idx]["title"],
                    "url": self.metadata[idx]["url"],
                    "score": float(score),
                }
            )
        return results

    def answer(self, question, max_new_tokens=400):
        retrieved = self.retrieve(question)
        generated = self.backend.generate(question, retrieved, max_new_tokens)
        sources = [{"title": c["title"], "url": c["url"]} for c in retrieved]
        return generated, sources
