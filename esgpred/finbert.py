"""Step 1-2: supervised fine-tuning of FinBERT and document embeddings."""
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup

import config as C

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
N_CLASSES = len(C.CLASSES)


def set_seed(seed=C.SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_tokenizer():
    tok = BertTokenizerFast.from_pretrained(C.FINBERT_NAME, do_lower_case=True)
    tok.model_max_length = 10 ** 9            # we split the reports ourselves
    return tok


def tokenize(texts, tokenizer, batch=64):
    out = []
    for i in tqdm(range(0, len(texts), batch), desc="Tokenization"):
        out += tokenizer(texts[i:i + batch], add_special_tokens=False)["input_ids"]
    return out


class Chunker:
    """Splits token sequences into the chunks used for fine-tuning and for embeddings."""

    def __init__(self, tokenizer):
        self.cls, self.sep, self.pad = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id

    def training_chunks(self, ids):
        """Overlapping 512-token windows (stride 256, at most 10 per report) for fine-tuning."""
        L, stride, max_n = C.FINETUNE["chunk_len"], C.FINETUNE["stride"], C.FINETUNE["max_chunks"]
        body = L - 2
        starts = [0] if len(ids) <= body else list(range(0, len(ids), stride))[:max_n]
        out = []
        for s in starts:
            seq = [self.cls] + ids[s:s + body] + [self.sep]
            pad = L - len(seq)
            out.append((seq + [self.pad] * pad, [1] * len(seq) + [0] * pad))
        return out

    @staticmethod
    def embedding_chunks(ids, segmentation="dynamic", body=510):
        """Dynamic: consecutive non-overlapping 510-token chunks covering the whole report.
        FixedN: N chunks of 510 tokens starting at N equally spaced positions of the report."""
        if not ids:
            return [[]]
        if segmentation == "dynamic":
            return [ids[i:i + body] for i in range(0, len(ids), body)]
        n_chunks = int(segmentation.replace("fixed", ""))
        n = len(ids)
        if n < 50:
            return [ids[:body]]
        starts = [(n * i) // n_chunks for i in range(n_chunks)]
        return [ids[s:s + body] for s in starts if ids[s:s + body]]


def focal_loss(logits, labels, alpha=None, gamma=2.0):
    ce = F.cross_entropy(logits.float(), labels, reduction="none")
    loss = (1 - torch.exp(-ce)) ** gamma * ce
    return (alpha[labels] * loss).mean() if alpha is not None else loss.mean()


class FinBERTTrainer:
    def __init__(self, tokens, y, doc_ids):
        self.tokens, self.y = tokens, y
        self.pos = {d: i for i, d in enumerate(doc_ids)}
        self.chunker = Chunker(load_tokenizer())

    def _dataset(self, docs):
        ids, att, lab = [], [], []
        for d in docs:
            for i, m in self.chunker.training_chunks(self.tokens[self.pos[d]]):
                ids.append(i); att.append(m); lab.append(int(self.y[self.pos[d]]))
        return TensorDataset(torch.tensor(ids), torch.tensor(att), torch.tensor(lab))

    @torch.no_grad()
    def _val_f1(self, model, loader):
        model.eval(); pred, true = [], []
        for ids, att, yy in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                lg = model(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE)).logits
            pred.append(lg.argmax(-1).cpu()); true.append(yy)
        return f1_score(torch.cat(true), torch.cat(pred), average="macro")

    def finetune(self, train_docs, val_docs, tag=""):
        """Fine-tunes FinBERT on train_docs with early stopping on the macro-F1 of the validation chunks."""
        hp = C.FINETUNE
        set_seed()
        tr = self._dataset(train_docs)
        dl = DataLoader(tr, batch_size=hp["batch"], shuffle=True, pin_memory=True)
        dv = DataLoader(self._dataset(val_docs), batch_size=hp["batch"] * 4, pin_memory=True)
        counts = np.bincount(tr.tensors[2].numpy(), minlength=N_CLASSES).astype(float)
        counts[counts == 0] = 1
        alpha = torch.tensor(1.0 / counts, dtype=torch.float)          # inverse class frequency
        alpha = (alpha / alpha.sum()).to(DEVICE)
        model = BertForSequenceClassification.from_pretrained(
            C.FINBERT_NAME, num_labels=N_CLASSES, ignore_mismatched_sizes=True).to(DEVICE)
        no_decay = ["bias", "LayerNorm.weight"]
        groups = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
                   "weight_decay": hp["weight_decay"]},
                  {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)],
                   "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups, lr=hp["lr"])
        total = len(dl) * hp["epochs"]
        sched = get_linear_schedule_with_warmup(opt, int(hp["warmup"] * total), total)
        best, best_state, bad = -1.0, None, 0
        for ep in range(hp["epochs"]):
            model.train()
            for ids, att, yy in tqdm(dl, desc=f"{tag} epoch {ep + 1}", leave=False):
                ids, att, yy = ids.to(DEVICE), att.to(DEVICE), yy.to(DEVICE)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                    logits = model(input_ids=ids, attention_mask=att).logits
                focal_loss(logits, yy, alpha, hp["gamma"]).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            f1 = self._val_f1(model, dv)
            print(f"  {tag} epoch {ep + 1}: validation macro-F1 (chunks) = {f1:.4f}", flush=True)
            if f1 > best:
                best, bad = f1, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= hp["patience"]:
                    break
        model.load_state_dict(best_state)
        return model, best

    @torch.no_grad()
    def embed(self, model, docs, segmentation="dynamic", max_batch=64):
        """Document embedding = mean of the [CLS] vectors of its chunks; class probabilities = mean over chunks."""
        model.eval()
        E = np.zeros((len(docs), model.config.hidden_size), np.float32)
        P = np.zeros((len(docs), N_CLASSES), np.float32)
        ch = self.chunker
        for n, d in enumerate(tqdm(docs, desc="Embeddings", leave=False)):
            chunks = ch.embedding_chunks(self.tokens[self.pos[d]], segmentation)
            H, LG = [], []
            for b in range(0, len(chunks), max_batch):
                batch = chunks[b:b + max_batch]
                L = max(len(c) for c in batch) + 2
                ids = torch.full((len(batch), L), ch.pad, dtype=torch.long)
                att = torch.zeros((len(batch), L), dtype=torch.long)
                for j, c in enumerate(batch):
                    seq = [ch.cls] + c + [ch.sep]
                    ids[j, :len(seq)] = torch.tensor(seq); att[j, :len(seq)] = 1
                ids, att = ids.to(DEVICE), att.to(DEVICE)
                out = model(input_ids=ids, attention_mask=att, token_type_ids=torch.zeros_like(ids),
                            output_hidden_states=True)
                H.append(out.hidden_states[-1][:, 0, :].float().cpu()); LG.append(out.logits.float().cpu())
            E[n] = torch.cat(H).mean(0).numpy()
            P[n] = F.softmax(torch.cat(LG), -1).mean(0).numpy()
        return E, P
