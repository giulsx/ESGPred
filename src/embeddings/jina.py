import json
import os
import shutil

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel, BertTokenizerFast, get_cosine_schedule_with_warmup

from config import (
    JINA_BASE_MODEL,
    JINA_CHUNK_SIZE,
    JINA_EPOCHS,
    JINA_FINETUNED_WEIGHTS,
    JINA_LOCAL_PATCHED_DIR,
    JINA_LR,
    JINA_MAX_CHUNKS,
    JINA_STRIDE,
    NUM_LABELS,
    SEED,
)

_PATCHES_MODELING = [
    ("from transformers.onnx import OnnxConfig", "OnnxConfig = object"),
    (
        "from transformers.pytorch_utils import (\n    apply_chunking_to_forward,\n"
        "    find_pruneable_heads_and_indices,\n    prune_linear_layer,\n)",
        """from transformers.pytorch_utils import apply_chunking_to_forward, prune_linear_layer

def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    mask = torch.ones(n_heads, head_size)
    heads = set(heads) - already_pruned_heads
    for head in heads:
        head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
        mask[head] = 0
    mask = mask.view(-1).contiguous().eq(1)
    index = torch.arange(len(mask))[mask].long()
    return heads, index
""",
    ),
    (
        "slopes = torch.Tensor(_get_alibi_head_slopes(n_heads)).to(device) * -1",
        "slopes = torch.Tensor(_get_alibi_head_slopes(n_heads)).to(relative_position.device) * -1",
    ),
    (
        "    config_class = JinaBertConfig",
        """    config_class = JinaBertConfig

    def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
        if head_mask is not None:
            head_mask = self._convert_head_mask_to_5d(head_mask, num_hidden_layers)
            if is_attention_chunked is True:
                head_mask = head_mask.unsqueeze(-1)
        else:
            head_mask = [None] * num_hidden_layers
        return head_mask
""",
    ),
]
_PATCHES_CONFIG = [("from transformers.onnx import OnnxConfig", "OnnxConfig = object")]


def download_and_patch_jina(local_dir: str = JINA_LOCAL_PATCHED_DIR):
    snapshot_download(repo_id=JINA_BASE_MODEL, local_dir=local_dir)

    files = {
        "modeling_bert.py": "https://huggingface.co/jinaai/jina-bert-implementation/resolve/main/modeling_bert.py",
        "configuration_bert.py": "https://huggingface.co/jinaai/jina-bert-implementation/resolve/main/configuration_bert.py",
    }
    for fname, url in files.items():
        dest = os.path.join(local_dir, fname)
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        with open(dest, "w", encoding="utf-8") as f:
            f.write(r.text)

    for fname, patches in [("modeling_bert.py", _PATCHES_MODELING), ("configuration_bert.py", _PATCHES_CONFIG)]:
        fpath = os.path.join(local_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            code = f.read()
        original = code
        for old, new in patches:
            code = code.replace(old, new)
        if code != original:
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(code)

    modeling_path = os.path.join(local_dir, "modeling_bert.py")
    with open(modeling_path, "r", encoding="utf-8") as f:
        content = f.read()
    if "_safe_dtype" not in content:
        dtype_fix = """

# ---- PATCH: fix StopIteration su PreTrainedModel.dtype ----
import transformers.modeling_utils as _mutils
def _safe_dtype(self):
    for p in self.parameters():
        if p.is_floating_point():
            return p.dtype
    return torch.float32
_mutils.PreTrainedModel.dtype = property(_safe_dtype)
# ---- FINE PATCH ----
"""
        with open(modeling_path, "a", encoding="utf-8") as f:
            f.write(dtype_fix)

    config_path = os.path.join(local_dir, "config.json")
    with open(config_path, "r") as f:
        config = json.load(f)
    config["auto_map"] = {
        "AutoConfig": "configuration_bert.JinaBertConfig",
        "AutoModel": "modeling_bert.JinaBertModel",
        "AutoModelForMaskedLM": "modeling_bert.JinaBertForMaskedLM",
        "AutoModelForSequenceClassification": "modeling_bert.JinaBertForSequenceClassification",
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    for cache_path in [
        os.path.expanduser("~/.cache/huggingface/modules/transformers_modules/jinaai"),
        os.path.expanduser("~/.cache/huggingface/modules/transformers_modules/jina_hyphen_local_hyphen_patched"),
    ]:
        if os.path.exists(cache_path):
            shutil.rmtree(cache_path)

    print(f"Modello Jina pronto in: {local_dir}")
    return local_dir


class JinaSlidingClassifier(nn.Module):
    def __init__(self, model_name, num_labels, config):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name, config=config, trust_remote_code=True, local_files_only=True, ignore_mismatched_sizes=True
        )
        hidden_size = config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, num_labels)
        )
        self.num_labels = num_labels

    def forward(self, input_ids, attention_mask):
        token_type_ids = torch.zeros_like(input_ids)
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        cls_emb = out.last_hidden_state[:, 0, :]
        return self.classifier(cls_emb)


def _tokenize_sliding(text, tokenizer):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunk_size = JINA_CHUNK_SIZE - 2
    chunks = []
    if len(tokens) <= chunk_size:
        seqs = [tokens]
    else:
        seqs = [tokens[i : i + chunk_size] for i in range(0, len(tokens), JINA_STRIDE)][:JINA_MAX_CHUNKS]

    for chunk in seqs:
        inp = [tokenizer.cls_token_id] + chunk + [tokenizer.sep_token_id]
        pad_len = JINA_CHUNK_SIZE - len(inp)
        attention_mask = [1] * len(inp) + [0] * pad_len
        inp = inp + [tokenizer.pad_token_id] * pad_len
        chunks.append((inp, attention_mask))
    return chunks


class _SlidingChunkDataset(torch.utils.data.Dataset):
    def __init__(self, df, valid_doc_ids, tokenizer):
        self.data = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Chunking"):
            if row.name not in valid_doc_ids:
                continue
            for inp, mask in _tokenize_sliding(row["text"], tokenizer):
                self.data.append(
                    {
                        "input_ids": torch.tensor(inp, dtype=torch.long),
                        "attention_mask": torch.tensor(mask, dtype=torch.long),
                        "label": torch.tensor(row["label"], dtype=torch.long),
                        "doc_id": row.name,
                    }
                )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def _collate_fn(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "doc_id": [b["doc_id"] for b in batch],
    }


def _focal_loss(logits, labels, alpha, gamma):
    ce_loss = F.cross_entropy(logits, labels, reduction="none")
    pt = torch.exp(-ce_loss)
    return (alpha[labels] * (1 - pt) ** gamma * ce_loss).mean()


def _evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False):
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            all_preds.extend(logits.argmax(-1).cpu().tolist())
            all_labels.extend(batch["label"].cpu().tolist())
    return accuracy_score(all_labels, all_preds), f1_score(all_labels, all_preds, average="macro")


def finetune_jina(df, device, local_dir: str = JINA_LOCAL_PATCHED_DIR, save_path: str = JINA_FINETUNED_WEIGHTS):
    torch.manual_seed(SEED)
    tokenizer = BertTokenizerFast.from_pretrained(local_dir)

    train_doc_ids, test_doc_ids = train_test_split(df.index, test_size=0.2, stratify=df["label"], random_state=SEED)
    train_ds = _SlidingChunkDataset(df, set(train_doc_ids), tokenizer)
    test_ds = _SlidingChunkDataset(df, set(test_doc_ids), tokenizer)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=_collate_fn, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=_collate_fn, num_workers=2, pin_memory=True)

    config = AutoConfig.from_pretrained(local_dir, trust_remote_code=True, local_files_only=True, num_labels=NUM_LABELS)
    config.is_decoder = False
    config.add_cross_attention = False
    model = JinaSlidingClassifier(local_dir, NUM_LABELS, config).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": JINA_LR},
            {"params": model.classifier.parameters(), "lr": JINA_LR},
        ],
        weight_decay=0.01,
    )
    gradient_acc_steps = 2
    steps_per_epoch = len(train_loader) // gradient_acc_steps
    total_steps = steps_per_epoch * JINA_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    train_labels = [train_ds[i]["label"].item() for i in range(len(train_ds))]
    class_counts = np.bincount(train_labels)
    alpha = torch.tensor(1.0 / class_counts, dtype=torch.float).to(device)
    alpha = alpha / alpha.sum()

    best_f1, patience, patience_counter = 0.0, 3, 0
    for epoch in range(JINA_EPOCHS):
        model.train()
        optimizer.zero_grad()
        for i, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}/{JINA_EPOCHS}")):
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss = _focal_loss(logits, batch["label"].to(device), alpha, gamma=2.0) / gradient_acc_steps
            loss.backward()
            if (i + 1) % gradient_acc_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        acc, f1 = _evaluate(model, test_loader, device)
        print(f"Epoch {epoch + 1}/{JINA_EPOCHS}: acc={acc:.4f} | f1_macro={f1:.4f}")

        if f1 > best_f1:
            best_f1, patience_counter = f1, 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    return save_path


def _load_jina_encoder(device, local_dir: str, weights_path: str):
    tokenizer = BertTokenizerFast.from_pretrained(local_dir)
    config = AutoConfig.from_pretrained(local_dir, trust_remote_code=True, local_files_only=True)
    config.is_decoder = False
    config.add_cross_attention = False

    model = AutoModel.from_pretrained(
        local_dir, config=config, trust_remote_code=True, local_files_only=True, torch_dtype=torch.float32
    )
    state_dict = torch.load(weights_path, map_location=device, weights_only=False)
    encoder_state_dict = {k[8:]: v for k, v in state_dict.items() if k.startswith("encoder.")}
    model.load_state_dict(encoder_state_dict)
    return tokenizer, model.eval().to(device)


def extract_jina_embeddings(df, device, local_dir: str = JINA_LOCAL_PATCHED_DIR, weights_path: str = JINA_FINETUNED_WEIGHTS):
    tokenizer, model = _load_jina_encoder(device, local_dir, weights_path)

    max_pos, chunk_size = 512, 510
    embs = []
    for txt in tqdm(df["text"], desc="Jina Embedding"):
        tk = tokenizer.encode(txt, add_special_tokens=False)
        chunks = [tk[i : i + chunk_size] for i in range(0, len(tk), chunk_size)] or [[]]

        ce = []
        with torch.no_grad():
            for c in chunks:
                if not c:
                    continue
                inp = ([tokenizer.cls_token_id] + c + [tokenizer.sep_token_id])[:max_pos]
                input_tensor = torch.tensor([inp]).to(device)
                out = model(
                    input_ids=input_tensor,
                    token_type_ids=torch.zeros_like(input_tensor).to(device),
                    attention_mask=torch.ones_like(input_tensor).to(device),
                )
                ce.append(out.last_hidden_state[:, 0, :].cpu().numpy().flatten())
        embs.append(np.mean(ce, axis=0) if ce else np.zeros(768))

    return np.vstack(embs)


def extract_jina_split_embeddings(
    df, device, local_dir: str = JINA_LOCAL_PATCHED_DIR, weights_path: str = JINA_FINETUNED_WEIGHTS, num_splits: int = 10
):
    tokenizer, model = _load_jina_encoder(device, local_dir, weights_path)

    hidden_size = 768
    X_emb = []
    for text in tqdm(df["text"], desc=f"Jina {num_splits}-Split Inference"):
        if not text:
            X_emb.append(np.zeros(hidden_size))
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
                input_tensor = torch.tensor([inp]).to(device)
                out = model(
                    input_ids=input_tensor,
                    token_type_ids=torch.zeros_like(input_tensor).to(device),
                    attention_mask=torch.ones_like(input_tensor).to(device),
                )
                embeddings.append(out.last_hidden_state[:, 0, :].cpu().numpy().flatten())

        X_emb.append(np.mean(embeddings, axis=0) if embeddings else np.zeros(hidden_size))

    return np.vstack(X_emb)
