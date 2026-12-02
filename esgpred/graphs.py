"""Step 3: sustainability graphs (semantic, description-based, sector-based) and their statistics.

Every graph is undirected, without self-loops, and is returned as three arrays
(u, v, w): the two endpoints of each edge (u < v) and its weight.
"""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import config as C


def semantic_graph(X, threshold):
    """Edge between two reports if the cosine similarity of their embeddings exceeds the threshold."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = (Xn @ Xn.T).astype(np.float32)
    np.fill_diagonal(S, 0)
    u, v = np.nonzero(np.triu(S > threshold, 1))
    return u, v, S[u, v].astype(np.float32)


def description_entities(descriptions):
    """Lemmatized nouns/proper nouns and named entities of each company description (SpaCy)."""
    import spacy
    nlp = spacy.load(C.SPACY_MODEL, disable=["parser"])
    unique = sorted(set(descriptions))
    terms = {}
    for text, doc in zip(unique, nlp.pipe(unique, batch_size=50)):
        words = [t.lemma_.lower().strip() for t in doc
                 if t.pos_ in {"NOUN", "PROPN"} and not t.is_stop and len(t.text) > 2]
        words += [e.text.lower().strip() for e in doc.ents
                  if e.label_ in {"ORG", "GPE", "PRODUCT", "PERSON", "LOC"} and len(e.text) > 2]
        terms[text] = " ".join(set(words))
    return [terms[d] for d in descriptions]


def jaccard_matrix(entity_docs):
    X = CountVectorizer(binary=True, min_df=2).fit_transform(entity_docs)
    inter = (X @ X.T).toarray().astype(np.float32)
    sizes = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
    union = sizes[:, None] + sizes[None, :] - inter
    J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    np.fill_diagonal(J, 0)
    return J


def description_graph(J, threshold, companies):
    """Edge if the Jaccard similarity of the company descriptions exceeds the threshold.
    Reports of the same company are not connected (their description is identical)."""
    u, v = np.nonzero(np.triu(J > threshold, 1))
    keep = companies[u] != companies[v]
    u, v = u[keep], v[keep]
    return u, v, J[u, v].astype(np.float32)


def sector_graph(sectors):
    """All reports of the same industrial sector are connected (cliques)."""
    us, vs = [], []
    for s in np.unique(sectors):
        if s in ("Unknown", "nan", ""):
            continue
        ids = np.where(sectors == s)[0]
        a, b = np.triu_indices(len(ids), 1)
        us.append(ids[a]); vs.append(ids[b])
    u, v = np.concatenate(us), np.concatenate(vs)
    return u, v, np.ones(len(u), np.float32)


def graph_statistics(u, v, y, n_nodes):
    """Number of edges, density, average degree, edge homophily and class-insensitive
    (adjusted) homophily of Lim et al. (2021)."""
    n_classes = len(C.CLASSES)
    e = len(u)
    stats = {"edges": e, "density": 2 * e / (n_nodes * (n_nodes - 1)), "avg_degree": 2 * e / n_nodes}
    stats["edge_homophily"] = float(np.mean(y[u] == y[v])) if e else float("nan")
    src, dst = np.concatenate([u, v]), np.concatenate([v, u])        # both directions
    p = np.bincount(y, minlength=n_classes) / len(y)
    h_hat = 0.0
    for c in range(n_classes):
        from_c = y[src] == c                                         # edges starting from class c
        if from_c.any():
            h_c = np.mean(y[dst[from_c]] == c)
            h_hat += max(0.0, h_c - p[c])
    stats["adjusted_homophily"] = float(h_hat / (n_classes - 1))
    return stats
