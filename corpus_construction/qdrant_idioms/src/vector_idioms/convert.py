import pandas as pd 
import itertools
import logging
import spacy
import re
from spacy.tokens import Doc

from .utils import generate_id, get_project_root, empty_text_cell, init_logging
from .spacy_models import nlp


logger = logging.getLogger(__name__)


BILONOZHENKO_TSV = "data/bilonozenko/ukrainian_idioms_bilonozhenko.tsv"
KONDOR_UK_EN_CSV = "data/uk_en/ukrainian_english_idioms.csv"
KONDOR_EN_UK_CSV = "data/en_uk/english_ukrainian_idioms.csv"
MIDAS_EN_JSON = "data/midas/EN_Idioms.json"
MALYUK_XLSX = "data/malyuk/Context for idioms.xlsx"


def read_malyuk_context(path=None, start=None, limit=None):
    path = path or get_project_root() / MALYUK_XLSX
    df = pd.read_excel(path, header=0, skiprows=start, nrows=limit)
    df.rename(columns={"kondor_id": "idiom_id"}, inplace=True)
    logger.info(df.head(1))
    return df


def read_midas_en(path=None):
    path = path or get_project_root() / MIDAS_EN_JSON
    df = pd.read_json(path, encoding="utf8")
    df.rename(columns={"Idiom": "idiom", "Meaning": "figurative_meaning", "Sentence": "example"}, 
            inplace=True)
    logger.info(df.head(1))
    return df


def read_bilonozhenko(path=None, start=None, limit=None):
    path = path or get_project_root() / BILONOZHENKO_TSV
    df = pd.read_csv(path, sep='\t', encoding="utf-8", header=0, skiprows=start, nrows=limit)
    logger.info(df.head(1))
    return df

def read_kondor_uk_en(path=None, start=None, limit=None):
    path = path or get_project_root() / KONDOR_UK_EN_CSV
    df = pd.read_csv(path, header=0, skiprows=start, nrows=limit)
    df.rename(columns={"ukrainian_idiom": "idiom", "english_translations": "translation"}, 
              inplace=True)
    logger.info(df.head(1))
    return df


def read_kondor_en_uk(path=None, start=None, limit=None):
    path = path or get_project_root() / KONDOR_EN_UK_CSV
    df = pd.read_csv(path, header=0, skiprows=start, nrows=limit)
    df.rename(columns={"english_idiom": "idiom", "ukrainian_translations": "translation"}, 
              inplace=True)
    logger.info(df.head(1))
    return df


def parse_idiom(text: str | Doc, lang="uk") -> dict:
    if isinstance(text, str):
        nlp_ = nlp(lang)
        doc = nlp_(text.lower())
    else:
        doc = text
    root_token = doc[:].root
    return dict(idiom_root=root_token.text, 
                idiom_root_len=len(root_token.text),
                idiom_root_lemma=root_token.lemma_, 
                idiom_root_pos=root_token.pos_,
                idiom_sent=len(list(doc.sents)),
                punct=list({t.text for t in doc if t.is_punct}),
                )

def split_numbers_semicolons(text: str) -> list[str]:
    pattern = r"[;\s]*\d+[.)]\s+"
    parts = re.split(pattern, text)
    if len(parts) == 1:
        pattern = r"\s*;\s*"
        parts = re.split(pattern, text)
    return [s for s in parts if s]


def convert_bilonozhenko(*, df=None, start=0, limit=None, batch_size=256):
    if df is None:
        logger.warning("No dataframe was provided, reading.")
        df = read_bilonozhenko()

    limit = limit or len(df)
    rows = [row for row in itertools.islice(df.itertuples(), start, start + limit) if not any([empty_text_cell(s) for s in [row.idiom, row.figurative_meaning, row.example]])]
    nlp_ = nlp("uk")
    docs_and_rows = nlp_.pipe([(r.idiom.lower(), r) for r in rows], as_tuples=True, batch_size=batch_size)

    for idiom_doc, row in docs_and_rows:
        if any([empty_text_cell(s) for s in [row.idiom, row.figurative_meaning, row.example]]):
            logger.warning("Row is incomplete: %s", row)
            continue
        line = row.Index
        idiom_id = f"UK_BIL_{line}"
        idiom_info = parse_idiom(idiom_doc)
        info = idiom_info | dict(lang="uk", source="Білоноженко", idiom=row.idiom, idiom_id=idiom_id)
        for field in ("idiom", "figurative_meaning", "example"):
            text = getattr(row, field)

            parts = split_numbers_semicolons(text)
            payload = info | dict(text=text, field=field, idx=-1 if len(parts) > 1 else 0)
            yield payload

            if len(parts) > 1:
                for idx, part in enumerate(parts):
                    payload = info | dict(text=part, field=field, idx=idx)
                    yield payload

def convert_kondor(idiom_lang, *, df=None, start=0, limit=None, batch_size=256):
    download_func = None
    trans_lang = None
    if idiom_lang == "uk":
        trans_lang = "en"
        download_func = read_kondor_uk_en
    elif idiom_lang == "en":
        trans_lang = "uk"
        download_func = read_kondor_en_uk
    else:
        ValueError("`idiom_lang` should be 'en' or 'uk'")
    source = f"kondor_{idiom_lang}_{trans_lang}"

    if df is None:
        logger.warning("No dataframe was provided, reading.")
        df = download_func()

    limit = limit or len(df)
    rows = [row for row in itertools.islice(df.itertuples(), start, start + limit) if not any([empty_text_cell(s) for s in [row.idiom, row.translation]])]
    nlp_ = nlp(idiom_lang)
    docs_and_rows = nlp_.pipe([(r.idiom.lower(), r) for r in rows], as_tuples=True, batch_size=batch_size)

    re_replace = [
        (re.compile(r"\bsmb(?:\.|\b)", flags=re.IGNORECASE), "somebody"),
        (re.compile(r"\bsmth(?:\.|\b)", flags=re.IGNORECASE), "something"),
    ]


    for idiom_doc, row in docs_and_rows:
        if any([empty_text_cell(s) for s in [row.idiom, row.translation]]):
            logger.warning("Row is incomplete: %s", row)
            continue
        line = row.Index
        idiom_id = f"{idiom_lang.upper()}_KON_{line}"
        idiom_info = parse_idiom(idiom_doc)
        info = idiom_info | dict(source=source, idiom=row.idiom, idiom_id=idiom_id)
        for field, lang in (("idiom", idiom_lang), ("translation", trans_lang)):
            text = getattr(row, field)
            for r, s in re_replace:
                text = r.sub(s, text)

            parts = split_numbers_semicolons(text)
            payload = info | dict(text=text, field=field, lang=lang, idx=-1 if len(parts) > 1 else 0)
            yield payload

            if len(parts) > 1:
                for idx, part in enumerate(parts):
                    payload = info | dict(text=part, field=field, lang=lang, idx=idx)
                    yield payload


def convert_midas_en(*, df=None, start=0, limit=None, batch_size=256):
    idiom_lang = "en"

    if df is None:
        logger.warning("No dataframe was provided, reading.")
        df = read_midas_en()

    limit = limit or len(df)
    rows = [row for row in itertools.islice(df.itertuples(), start, start + limit)]
    nlp_ = nlp(idiom_lang)
    docs_and_rows = nlp_.pipe([(r.idiom[0], r) for r in rows], as_tuples=True, batch_size=batch_size)

    source = f"{idiom_lang.upper()}_MIDAS"

    for idiom_doc, row in docs_and_rows:
        # if any([empty_text_cell(s) for s in [row.idiom, row.translation]]):
        #     logger.warning("Row is incomplete: %s", row)
        #     continue
        line = row.ID
        idiom_id = f"{source}_{line}"
        idiom_info = parse_idiom(idiom_doc)
        info = idiom_info | dict(source=source, idiom=row.idiom[0], idiom_id=idiom_id)
        for field in ("idiom", "figurative_meaning", "example"):
            value = getattr(row, field)
            if isinstance(value, list):
                parts = value
            else:
                parts = [value]

            for idx, text in enumerate(parts):
                payload = info | dict(text=text, field=field, lang=idiom_lang, idx=idx)
                yield payload


def convert_malyuk_context(*, df=None, start=0, limit=None, batch_size=256):
    idiom_lang = "uk"

    if df is None:
        logger.warning("No dataframe was provided, reading.")
        df = read_malyuk_context()

    limit = limit or len(df)
    rows = [row for row in itertools.islice(df.itertuples(), start, start + limit)]

    source = "malyuk_context"

    for row in rows:
        idiom_id = row.idiom_id
        info = dict(source=source, idiom=row.idiom, idiom_id=idiom_id)
        for field in ("sentences", ):
            value = getattr(row, field)
            parts = [s.strip() for s in value.split("\n")]
            parts = [s for s in parts if s]

            for idx, text in enumerate(parts):
                payload = info | dict(text=text, field="example", lang=idiom_lang, idx=idx)
                yield payload


def main():
    init_logging()
    for i, payload in enumerate(convert_malyuk_context(start=0, limit=10)):
        print(f"== {i} == ")
        print(generate_id(payload))
        for k, v in payload.items():
            print(k, ":", v)

    # for i, payload in enumerate(convert_midas_en(start=119, limit=10)):
    #     print(f"== {i} == ")
    #     print(generate_id(payload))
    #     for k, v in payload.items():
    #         print(k, ":", v)
    # for i, payload in enumerate(convert_bilonozhenko(start=15, limit=5)):
    #     print(f"== {i} == ")
    #     for k, v in payload.items():
    #         print(k, ":", v)
    # for i, payload in enumerate(convert_kondor("en", start=4502, limit=5)):
    #     print(f"== {i} == ")
    #     print(generate_id(payload))
    #     for k, v in payload.items():
    #         print(k, ":", v)


if __name__ == "__main__":
    main()
