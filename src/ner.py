import spacy
from tqdm.auto import tqdm


def extract_spacy_entities(df, model_name: str = "en_core_web_sm"):
    nlp = spacy.load(model_name, disable=["parser"])
    docs_extracted = []

    for doc in tqdm(nlp.pipe(df["text"], batch_size=20, n_process=1), total=len(df), desc="Extraction"):
        words = []
        for token in doc:
            if token.pos_ in {"NOUN", "PROPN"} and not token.is_stop and len(token.text) > 2:
                words.append(token.lemma_.lower().strip())
        for ent in doc.ents:
            if ent.label_ in {"ORG", "GPE", "PRODUCT", "PERSON", "LOC"} and len(ent.text) > 2:
                words.append(ent.text.lower().strip())
        docs_extracted.append(" ".join(set(words)))

    return docs_extracted
