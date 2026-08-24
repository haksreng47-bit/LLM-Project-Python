
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

import config

os.makedirs(config.ADAPTER_OUTPUT_DIR, exist_ok=True)


def load_training_dataset():
    records = []
    with open(config.TRAIN_DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    if not records:
        raise RuntimeError(
            f"No training examples found in {config.TRAIN_DATA_PATH}. "
            "Run 02_preprocess_data.py before fine-tuning."
        )

    def to_chat_text(example):
        messages = [
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["output"]},
        ]
        return {"messages": messages}

    return Dataset.from_list([to_chat_text(r) for r in records])


def format_for_training(example, tokenizer):
    text = tokenizer.apply_chat_template(
        example["messages"], tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


def main():
    print(f"Loading base model: {config.BASE_MODEL_NAME}")

    if not torch.cuda.is_available():
        print("CUDA GPU is not available. Skipping LoRA fine-tuning because this project requires GPU acceleration for QLoRA training.")
        print("You can still run the RAG chatbot with the base model using step 05.")
        return

    compute_dtype = torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=compute_dtype,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("Loading and formatting training data...")
    dataset = load_training_dataset()
    dataset = dataset.map(lambda ex: format_for_training(ex, tokenizer))

    training_args = TrainingArguments(
        output_dir=config.ADAPTER_OUTPUT_DIR,
        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=config.PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.LEARNING_RATE,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
        bf16=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=config.MAX_SEQ_LENGTH,
        tokenizer=tokenizer,
    )

    print("Starting fine-tuning...")
    trainer.train()

    print(f"Saving LoRA adapter to {config.ADAPTER_OUTPUT_DIR}")
    trainer.model.save_pretrained(config.ADAPTER_OUTPUT_DIR)
    tokenizer.save_pretrained(config.ADAPTER_OUTPUT_DIR)

    print("\nFine-tuning complete.")


if __name__ == "__main__":
    main()
