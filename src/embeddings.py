"""Pretrained language-model embeddings for symptoms and product names.

Symptoms: SapBERT (a BERT model trained so that synonyms of the same medical concept get
similar vectors). We take the [CLS] token vector. Each unique symptom term is embedded ONCE
(lowercased) and a report vector is built by pooling the vectors of its symptoms.

Products: all-MiniLM-L6-v2, a small general-purpose sentence model. Each unique product name is
embedded once. "REDACTED" gets a zero vector (the `product_redacted` flag tells the model).

The embedding models are frozen (we never train them, and they never see our labels), so
embedding terms that only occur in the test set is not leakage: it is exactly the situation the
model faces when a new report with an unseen symptom arrives.

All vectors are cached in cache/*.npy so they are computed only once.
"""
import json

import numpy as np
import torch

from . import config


def _cache_paths(name):
    return config.CACHE_DIR / f"{name}.npy", config.CACHE_DIR / f"{name}_index.json"


def _load_cache(name):
    vec_path, idx_path = _cache_paths(name)
    if vec_path.exists() and idx_path.exists():
        meta = json.loads(idx_path.read_text())
        return np.load(vec_path), meta
    return None, None


def _save_cache(name, vectors, meta):
    vec_path, idx_path = _cache_paths(name)
    np.save(vec_path, vectors)
    idx_path.write_text(json.dumps(meta))


# ======================================================================= symptoms
def _embed_cls(texts, model_name, batch_size=128):
    """[CLS] vector of a HuggingFace BERT model for each text (no gradient, CPU is fine)."""
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                              max_length=32, return_tensors="pt")
            cls = model(**batch).last_hidden_state[:, 0, :]   # first token = [CLS]
            out.append(cls.numpy())
    return np.vstack(out).astype(np.float32)


def symptom_term_vectors(all_terms):
    """Return (vectors, term->row index, model name). Uses SapBERT, falls back to BioLORD."""
    vectors, meta = _load_cache("symptom_terms")
    if vectors is not None and set(all_terms) <= set(meta["terms"]):
        return vectors, {t: i for i, t in enumerate(meta["terms"])}, meta["model"]

    terms = sorted(set(all_terms))
    lower = [t.lower() for t in terms]
    try:
        vectors = _embed_cls(lower, config.SYMPTOM_MODEL)
        model_name = config.SYMPTOM_MODEL
    except Exception as err:  # e.g. download problem
        print(f"SapBERT failed ({err}); falling back to {config.SYMPTOM_MODEL_FALLBACK}")
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(config.SYMPTOM_MODEL_FALLBACK)
        vectors = st.encode(lower, batch_size=128, show_progress_bar=False).astype(np.float32)
        model_name = config.SYMPTOM_MODEL_FALLBACK
    _save_cache("symptom_terms", vectors, {"terms": terms, "model": model_name})
    return vectors, {t: i for i, t in enumerate(terms)}, model_name


def pool_reports(symptom_lists, term_vectors, term_index, how="mean"):
    """One vector per report from its symptom vectors.

    how="mean"     -> average of the symptom vectors (dimension d)
    how="mean_max" -> [average | element-wise maximum] (dimension 2d)
    Reports with no symptoms get a zero vector.
    """
    d = term_vectors.shape[1]
    width = d if how == "mean" else 2 * d
    out = np.zeros((len(symptom_lists), width), dtype=np.float32)
    for i, lst in enumerate(symptom_lists):
        rows = [term_index[s] for s in lst if s in term_index]
        if not rows:
            continue
        vecs = term_vectors[rows]
        if how == "mean":
            out[i] = vecs.mean(axis=0)
        else:
            out[i, :d] = vecs.mean(axis=0)
            out[i, d:] = vecs.max(axis=0)
    return out


# ======================================================================= products
def product_name_vectors(all_names):
    """Return (vectors, name->row index). REDACTED is mapped to a zero vector."""
    vectors, meta = _load_cache("product_names")
    if vectors is not None and set(all_names) <= set(meta["names"]):
        return vectors, {n: i for i, n in enumerate(meta["names"])}

    from sentence_transformers import SentenceTransformer
    names = sorted(set(all_names))
    model = SentenceTransformer(config.PRODUCT_MODEL)
    vectors = model.encode([n.lower() for n in names], batch_size=256,
                           show_progress_bar=False).astype(np.float32)
    if "REDACTED" in names:
        vectors[names.index("REDACTED")] = 0.0   # no information about the product

    _save_cache("product_names", vectors, {"names": names})
    return vectors, {n: i for i, n in enumerate(names)}


def report_product_vectors(product_names, vectors, index):
    return np.stack([vectors[index[n]] for n in product_names]).astype(np.float32)


# ======================================================================= sanity check
def nearest_neighbours(query, vectors, index, k=5):
    """k most similar items to `query` by cosine similarity (excluding the query itself)."""
    names = list(index)
    normed = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)
    sims = normed @ normed[index[query]]
    order = [i for i in np.argsort(-sims) if names[i] != query][:k]
    return [(names[i], float(sims[i])) for i in order]


# ======================================================================= convenience
def embedding_blocks(d, pooling="mean"):
    """Build the three NN input blocks for train / val / test.

    Returns three dicts {split: array}: symptom vectors, product vectors, tabular features.
    `d` is the dict returned by data.prepare_data().
    """
    splits = ["train", "val", "test"]
    reports = d["reports"]
    term_vecs, term_index, _ = symptom_term_vectors([s for lst in reports["symptom_list"] for s in lst])
    prod_vecs, prod_index = product_name_vectors(reports["product_name"].tolist())
    symptoms = {k: pool_reports(d[k]["symptom_list"], term_vecs, term_index, pooling) for k in splits}
    products = {k: report_product_vectors(d[k]["product_name"], prod_vecs, prod_index) for k in splits}
    tabular = {k: d["tabular"].transform(d[k]).astype(np.float32) for k in splits}
    return symptoms, products, tabular
