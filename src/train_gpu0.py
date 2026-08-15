import os
import math
import pandas as pd
import torch
from datasets import load_dataset
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerFast,
    TrainerCallback,
)

# Lock to GPU 0
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


class JournalCSVLogger(TrainerCallback):
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.log_history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            try:
                perplexity = math.exp(logs["loss"])
            except OverflowError:
                perplexity = float("inf")

            log_entry = {
                "step": state.global_step,
                "epoch": round(state.epoch, 3),
                "loss": logs.get("loss"),
                "learning_rate": logs.get("learning_rate"),
                "perplexity": perplexity,
            }
            self.log_history.append(log_entry)
            os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            pd.DataFrame(self.log_history).to_csv(self.csv_path, index=False)


def run_gpu0():
    architectures = {
        "tiny": {"layers": 6, "heads": 8, "embed": 512},
        "small": {"layers": 12, "heads": 12, "embed": 768},
        "medium": {"layers": 24, "heads": 16, "embed": 1024},
    }

    # --- UPDATED PATHS ---
    TOKENIZER_DIR = "tokenizer/hf_tokenizer"
    DATA_PATH = "data_prep/data.jsonl"

    print("🔧 Loading Tokenizer...")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER_DIR)
    tokenizer.add_special_tokens(
        {
            "pad_token": "<pad>",
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
        }
    )

    print("📖 Loading Dataset...")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")

    def tokenize_func(examples):
        return tokenizer(
            examples["text"], truncation=True, max_length=128, padding="max_length"
        )

    tokenized_dataset = dataset.map(
        tokenize_func, batched=True, remove_columns=["text"]
    )

    for size, params in architectures.items():
        print(f"\n🚀 STARTING GPU 0: GPT2-{size.upper()}")

        # --- UPDATED LOG & MODEL PATHS ---
        log_csv = f"logs/transformer_{size}_v2.csv"
        final_dir = f"models/gpt2-{size}_final"

        config = GPT2Config(
            vocab_size=len(tokenizer),
            n_positions=128,
            n_ctx=128,
            n_layer=params["layers"],
            n_head=params["heads"],
            n_embd=params["embed"],
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        model = GPT2LMHeadModel(config)

        training_args = TrainingArguments(
            output_dir=f"models/gpt2-{size}",
            num_train_epochs=15,
            per_device_train_batch_size=128,
            learning_rate=5e-4,
            lr_scheduler_type="cosine",
            warmup_steps=1000,
            weight_decay=0.1,
            logging_steps=50,
            save_strategy="epoch",
            save_total_limit=1,
            bf16=True,
            tf32=True,
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=DataCollatorForLanguageModeling(
                tokenizer=tokenizer, mlm=False
            ),
            callbacks=[JournalCSVLogger(log_csv)],
        )

        trainer.train()
        trainer.save_model(final_dir)
        tokenizer.save_pretrained(final_dir)

        del model, trainer
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run_gpu0()
