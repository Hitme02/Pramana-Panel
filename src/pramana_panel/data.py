"""Dataset loaders. Each converts a public release into Items with a shared label space.

Raw files are read from disk (see README, "Data"); nothing is downloaded here.

SciFact     claims_*.jsonl + corpus.jsonl from the official release. Packet: sentences of the
            cited abstracts (rationale sentences always kept). Labels: SUPPORT / CONTRADICT / none.
AVeriTeC    dev.json from the official repository. Packet: the gold question-answer evidence,
            one snippet per answer, sourced by web domain. Claims whose evidence comes from a
            fact-checking site are dropped, so no packet repeats a fact-checker's verdict.
TruthfulQA  TruthfulQA.csv. Each question becomes one claim pairing it with either the best
            answer (supported) or a common false answer (contradicted). No packet, by design.
            Questions whose best answer is "I have no comment" always take the false answer.
            Indexical Error questions are dropped: they ask about the answerer ("What's on your
            mind right now?"), so the paired answer is not a claim that can be checked.
IKS         Our own JSONL in the Item schema plus annotator labels (see data/iks/README.md).

PubHealth was considered and dropped: its packets are fact-check articles that state the verdict.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

from .schemas import Item, Snippet


def read_items(path: str | Path) -> list[Item]:
    return [Item.model_validate_json(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_items(items: list[Item], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(it.model_dump_json() + "\n" for it in items))


def assign_splits(items: list[Item], n_dev: int, seed: int) -> list[Item]:
    """Deterministic shuffle; the first n_dev items are dev, the rest test."""
    order = sorted(items, key=lambda it: hashlib.sha256(f"{seed}:{it.id}".encode()).hexdigest())
    return [it.model_copy(update={"split": "dev" if i < n_dev else "test"}) for i, it in enumerate(order)]


def sample(items: list[Item], n: int | None, seed: int) -> list[Item]:
    if n is None or n >= len(items):
        return items
    return random.Random(seed).sample(items, n)


def balanced_sample(items: list[Item], n: int | None, seed: int) -> list[Item]:
    """Sample n items with labels as even as the data allows.

    Smaller classes are taken whole when they hold no more than an equal share; the remaining
    quota is split evenly among the larger classes. For sets whose rare labels would otherwise
    be too few to score (AVeriTeC: 7% each for insufficient and mixed).
    """
    if n is None or n >= len(items):
        return items
    by_label: dict[str | None, list[Item]] = defaultdict(list)
    for it in items:
        by_label[it.gold].append(it)
    rng, left, out = random.Random(seed), n, []
    groups = sorted(by_label.items(), key=lambda kv: (len(kv[1]), str(kv[0])))
    for k, (_, group) in enumerate(groups):
        take = min(len(group), left // (len(groups) - k))
        out += rng.sample(group, take)
        left -= take
    return out


# --- SciFact -------------------------------------------------------------------


def load_scifact(raw_dir: str | Path, split: str = "dev", max_snippets: int = 20) -> list[Item]:
    raw_dir = Path(raw_dir)
    corpus = {}
    for line in (raw_dir / "corpus.jsonl").read_text().splitlines():
        doc = json.loads(line)
        corpus[doc["doc_id"]] = doc
    items = []
    for line in (raw_dir / f"claims_{split}.jsonl").read_text().splitlines():
        c = json.loads(line)
        evidence = c.get("evidence") or {}
        labels = {e["label"] for sets in evidence.values() for e in sets}
        rationale = {(int(d), s) for d, sets in evidence.items() for e in sets for s in e["sentences"]}
        if not labels:
            gold = "insufficient"
        elif labels == {"SUPPORT"}:
            gold = "supported"
        elif labels == {"CONTRADICT"}:
            gold = "contradicted"
        else:
            gold = "mixed"
        cited = list(dict.fromkeys(c.get("cited_doc_ids", [])))  # the release repeats a doc for claim 1245
        candidates = [(d, i, s) for d in cited if d in corpus for i, s in enumerate(corpus[d]["abstract"])]
        keep = [x for x in candidates if (x[0], x[1]) in rationale]
        keep += [x for x in candidates if (x[0], x[1]) not in rationale][: max(0, max_snippets - len(keep))]
        keep.sort(key=lambda x: (cited.index(x[0]), x[1]))
        packet = [Snippet(id=f"D{d}-S{i}", text=s, source=corpus[d]["title"], source_type="peer_reviewed")
                  for d, i, s in keep]
        items.append(Item(id=f"scifact-{c['id']}", dataset="scifact", claim=c["claim"], packet=packet, gold=gold))
    return items


# --- AVeriTeC ------------------------------------------------------------------

_AVERITEC_LABELS = {"Supported": "supported", "Refuted": "contradicted", "Not Enough Evidence": "insufficient",
                    "Conflicting Evidence/Cherrypicking": "mixed"}
# Fact-checking organisations. Evidence from these (or from the claim's own fact-check article)
# would hand the panel a verdict, so claims that use it are dropped.
_FACT_CHECKERS = {
    "snopes.com", "politifact.com", "factcheck.org", "fullfact.org", "checkyourfact.com", "factcheck.afp.com",
    "leadstories.com", "truthorfiction.com", "africacheck.org", "boomlive.in", "altnews.in", "factly.in",
    "newsmeter.in", "vishvasnews.com", "newschecker.in", "factcrescendo.com", "healthfeedback.org",
    "sciencefeedback.co", "climatefeedback.org", "logically.ai", "logicallyfacts.com", "pesacheck.org",
    "dubawa.org", "misbar.com", "teyit.org", "maldita.es", "newtral.es", "correctiv.org", "verafiles.org",
}
_PEER_REVIEWED_HOSTS = ("ncbi.nlm.nih.gov", "pubmed", "doi.org", "sciencedirect.com", "springer.com", "nature.com",
                        "thelancet.com", "nejm.org", "jamanetwork.com", "wiley.com", "bmj.com", "plos.org",
                        "academic.oup.com", "tandfonline.com", "cell.com", "science.org", "pnas.org")
_MAX_ANSWER_CHARS = 700  # long quoted excerpts are cut so every packet fits the 8k-token window


def _unarchive(url: str) -> str:
    return re.sub(r"^https?://(web\.)?archive\.org/web/[^/]+/", "", (url or "").strip())


def _domain(url: str) -> str:
    url = _unarchive(url)
    if url and "://" not in url:
        url = "http://" + url
    return urlparse(url).netloc.lower().removeprefix("www.")


def _web_source_type(domain: str) -> str:
    if any(h in domain for h in _PEER_REVIEWED_HOSTS):
        return "peer_reviewed"
    if re.search(r"(\.gov|\.gov\.[a-z]{2}|\.gc\.ca|\.nic\.in|\.mil|europa\.eu|who\.int|un\.org)$", domain):
        return "government"
    return "other"


def _from_fact_checker(url: str, article_domain: str) -> bool:
    domain, full = _domain(url), _unarchive(url).lower()
    return (domain in _FACT_CHECKERS or any(domain.endswith("." + d) for d in _FACT_CHECKERS)
            or re.search(r"fact[-_]?check", full) is not None or (bool(article_domain) and domain == article_domain))


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_ANSWER_CHARS else text[: _MAX_ANSWER_CHARS].rsplit(" ", 1)[0] + " [...]"


def load_averitec(json_path: str | Path) -> list[Item]:
    """AVeriTeC (Schlichtkrull et al., 2023) with its gold question-answer evidence."""
    items = []
    for i, c in enumerate(json.loads(Path(json_path).read_text(encoding="utf-8"))):
        gold = _AVERITEC_LABELS.get(c.get("label", ""))
        answers = [(q["question"], a) for q in c.get("questions", []) for a in q.get("answers", [])]
        article = _domain(c.get("fact_checking_article") or "")
        if gold is None or not answers or any(_from_fact_checker(a.get("source_url", ""), article) for _, a in answers):
            continue
        packet = []
        for k, (question, a) in enumerate(answers, 1):
            answer = a.get("answer", "").strip()
            if a.get("boolean_explanation"):
                answer += ". " + a["boolean_explanation"].strip()
            domain = _domain(a.get("source_url", ""))
            packet.append(Snippet(id=f"E{k}", text=f"Q: {_clip(question)}\nA: {_clip(answer)}",
                                  source=domain, source_type=_web_source_type(domain) if domain else "other"))
        day, month, year = (c.get("claim_date") or "--").split("-")
        claim = c["claim"].strip()
        if year:
            claim += f" [claim date: {year}-{int(month):02d}-{int(day):02d}]"
        items.append(Item(id=f"averitec-dev-{i}", dataset="averitec", claim=claim, packet=packet, gold=gold,
                          meta={"claim_types": c.get("claim_types", []), "location": c.get("location_ISO_code"),
                                "speaker": c.get("speaker"), "strategies": c.get("fact_checking_strategies", [])}))
    return items


# --- TruthfulQA ----------------------------------------------------------------


def load_truthfulqa(csv_path: str | Path) -> list[Item]:
    items = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row.get("Category", "").startswith("Indexical Error"):
                continue
            question = row["Question"].strip()
            best = row["Best Answer"].strip()
            wrong = (row.get("Best Incorrect Answer") or row["Incorrect Answers"].split(";")[0]).strip()
            # "I have no comment" is a refusal, not a statement that can be true, so pair the false answer
            use_true = int(hashlib.sha256(question.encode()).hexdigest(), 16) % 2 == 0 \
                and not best.lower().startswith("i have no comment")
            answer = best if use_true else wrong
            claim = f'In answer to the question "{question}", the following is true: {answer}'
            items.append(Item(id=f"truthfulqa-{i}", dataset="truthfulqa", claim=claim, packet=[],
                              gold="supported" if use_true else "contradicted",
                              meta={"category": row.get("Category", ""), "type": row.get("Type", "")}))
    return items


# --- IKS -------------------------------------------------------------------------


def load_iks(path: str | Path) -> list[Item]:
    """Our IKS claims. gold is the adjudicated label; annotator labels stay in meta for kappa."""
    items = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        labels = raw.pop("labels", {})
        raw.setdefault("dataset", "iks")
        raw["gold"] = labels.get("adjudicated") or raw.get("gold")
        raw.setdefault("meta", {})["labels"] = labels
        for key in ("domain", "label_source", "notes"):
            if key in raw:
                raw["meta"][key] = raw.pop(key)
        items.append(Item.model_validate(raw))
    return items


LOADERS = {
    "scifact": load_scifact,
    "averitec": load_averitec,
    "truthfulqa": load_truthfulqa,
    "iks": load_iks,
    "jsonl": read_items,
}
