import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertModel,
    BertTokenizerFast,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from config import FINBERT_BASE_MODEL, FINBERT_EPOCHS, FINBERT_FINETUNED_PATH, FINBERT_LR, NUM_LABELS, SEED


class FocalLossTrainer(Trainer):

    def __init__(self, *args, alpha=None, gamma=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.gamma = gamma

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[labels]
            focal_loss = alpha_t * focal_loss

        loss = focal_loss.mean()
        return (loss, outputs) if return_outputs else loss


def _compute_metrics(p):
    preds = p.predictions.argmax(-1)
    return {
        "acc": accuracy_score(p.label_ids, preds),
        "f1_macro": f1_score(p.label_ids, preds, average="macro"),
    }


def finetune_finbert(df, device, save_path: str = FINBERT_FINETUNED_PATH):
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_BASE_MODEL, use_fast=True)
    tokenizer.model_max_length = 512

    all_chunks, all_labels, all_doc_ids = [], [], []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Chunking"):
        tokens = tokenizer.encode(row["text"], add_special_tokens=False)
        stride = 256
        if len(tokens) <= 510:
            chunks_text = [row["text"]]
        else:
            chunks_text = []
            for i in range(0, len(tokens), stride):
                if len(chunks_text) >= 10:
                    break
                chunk_t = tokens[i : i + 510]
                chunks_text.append(tokenizer.decode(chunk_t, skip_special_tokens=True))

        for c in chunks_text:
            all_chunks.append(c)
            all_labels.append(row["label"])
            all_doc_ids.append(idx)

    encodings = tokenizer(all_chunks, truncation=True, padding="max_length", max_length=512)
    dataset = Dataset.from_dict(
        {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "labels": all_labels,
            "doc_id": all_doc_ids,
        }
    )

    train_idx, test_idx = train_test_split(df.index, test_size=0.2, stratify=df["label"], random_state=SEED)
    train_ds = dataset.select([i for i, d in enumerate(dataset["doc_id"]) if d in train_idx])
    test_ds = dataset.select([i for i, d in enumerate(dataset["doc_id"]) if d in test_idx])

    model = AutoModelForSequenceClassification.from_pretrained(
        FINBERT_BASE_MODEL, num_labels=NUM_LABELS, ignore_mismatched_sizes=True
    ).to(device)

    class_counts = np.bincount([dataset[i]["labels"] for i in range(len(train_ds))])
    alpha = 1.0 / torch.tensor(class_counts, dtype=torch.float).to(device)
    alpha = alpha / alpha.sum()

    args = TrainingArguments(
        output_dir="./finbert_focal",
        learning_rate=FINBERT_LR,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=FINBERT_EPOCHS,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        report_to="none",
        fp16=torch.cuda.is_available(),
        warmup_ratio=0.1,
    )

    trainer = FocalLossTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=_compute_metrics,
        alpha=alpha,
        gamma=2.0,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)
    return save_path


def extract_finbert_embeddings(df, device, model_path: str):
    tokenizer = BertTokenizerFast.from_pretrained(model_path, do_lower_case=True)
    model = BertModel.from_pretrained(model_path).to(device).eval()

    embs = []
    for txt in tqdm(df["text"], desc="BERT Embedding"):
        tk = tokenizer.encode(txt, add_special_tokens=False)
        chunk_size = 510
        chunks = [tk[i : i + chunk_size] for i in range(0, len(tk), chunk_size)] or [[]]

        ce = []
        with torch.no_grad():
            for c in chunks:
                if not c:
                    continue
                inp = [tokenizer.cls_token_id] + c + [tokenizer.sep_token_id]
                ce.append(model(torch.tensor([inp]).to(device))[0][:, 0, :].cpu().numpy().flatten())
        embs.append(np.mean(ce, axis=0) if ce else np.zeros(768))

    return np.vstack(embs)


def extract_finbert_5split_embeddings(df, device, model_path: str, num_splits: int = 5):
    tokenizer = BertTokenizerFast.from_pretrained(model_path, do_lower_case=True)
    model = BertModel.from_pretrained(model_path).to(device).eval()

    X_emb = []
    for text in tqdm(df["text"], desc=f"{num_splits}-Split Inference"):
        if not text:
            X_emb.append(np.zeros(768))
            continue

        tokens = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        n = len(tokens)

        if n < 50:
            chunk_list = [tokens[:510]]
        else:
            chunk_list = []
            for i in range(num_splits):
                start_idx = (n * i) // num_splits
                end_idx = min(start_idx + 510, n)
                chunk = tokens[start_idx:end_idx]
                if chunk:
                    chunk_list.append(chunk)

        embeddings = []
        with torch.no_grad():
            for chk in chunk_list:
                if not chk:
                    continue
                inp = [tokenizer.cls_token_id] + chk + [tokenizer.sep_token_id]
                input_ids = torch.tensor([inp]).to(device)
                attention_mask = torch.ones_like(input_ids).to(device)
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                embeddings.append(out.last_hidden_state[:, 0, :].cpu().numpy().flatten())

        X_emb.append(np.mean(embeddings, axis=0) if embeddings else np.zeros(768))

    return np.vstack(X_emb)
