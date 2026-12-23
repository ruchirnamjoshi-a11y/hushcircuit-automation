"""Research agent for health / how-your-body-works videos: every fact in a
script has to come from a real paper.

1. plan_searches -- Gemini turns a plain question ("why do knuckles crack?")
   into a few precise PubMed searches.
2. find_papers -- PubMed (free, no key) returns titles + abstracts. Papers
   with no abstract are dropped: there'd be nothing to check a claim against.
3. extract_claims -- Gemini pulls out plain-English claims, each with the
   exact sentence from the abstract that supports it. Then code, not the
   model, checks that sentence really is in that abstract, word for word.
   A claim whose quote can't be found is thrown away.
4. write_script -- the doodle script may only state facts from those
   claims, and every factual line says which claims it rests on.
5. check_script -- a separate pass compares each line with the quotes it
   cites and sends the script back if anything is stretched.

The video description lists every paper used, so viewers can check.
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import date
from typing import Optional

import requests

from pipeline.config import ROOT_DIR, Track
from pipeline.doodle_script import (
    PICTURE_RULES,
    SCRIPT_SCHEMA as DOODLE_SCHEMA,
    DoodleScript,
    DoodleScriptError,
    DoodleScriptRejected,
    _slug,
    ask,
    past_titles,
    to_dict,
    validate,
)

PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PAPERS_PER_SEARCH = 25
MAX_PAPERS = 40
MAX_DRAFTS = 4

# Strongest evidence first; the script is told to say "one study found" for
# anything that isn't a review.
EVIDENCE_RANK = {
    "Meta-Analysis": 0, "Systematic Review": 0, "Practice Guideline": 0, "Guideline": 0,
    "Review": 1, "Randomized Controlled Trial": 2, "Clinical Trial": 2,
    "Case Reports": 4, "Letter": 4, "Comment": 4, "Editorial": 4,
}


class ResearchFailed(RuntimeError):
    """Not enough real, checkable evidence to make a video on this topic."""


@dataclass
class Paper:
    pmid: str
    title: str
    year: str
    journal: str
    kind: str  # e.g. "Review", "Study", "Case Reports"
    abstract: str
    doi: str = ""

    @property
    def link(self) -> str:
        return f"https://doi.org/{self.doi}" if self.doi else f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


@dataclass
class Claim:
    id: int
    claim: str  # plain English
    quote: str  # word for word from the paper's abstract
    pmid: str


@dataclass
class Research:
    topic: str
    papers: list[Paper]
    claims: list[Claim]

    def paper(self, pmid: str) -> Paper:
        return next(p for p in self.papers if p.pmid == pmid)

    def cited_papers(self, script: DoodleScript) -> list[Paper]:
        used = {c for s in script.shots for c in s.claims}
        pmids = list(dict.fromkeys(c.pmid for c in self.claims if c.id in used))
        return [self.paper(p) for p in pmids]


# --- PubMed ---------------------------------------------------------------


def _pubmed(endpoint: str, **params) -> requests.Response:
    params = {"db": "pubmed", "tool": "doodle-research", **params}
    for attempt in range(4):
        response = requests.get(PUBMED + endpoint, params=params, timeout=60)
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(2 * (attempt + 1))  # no API key: 3 requests a second at most
            continue
        response.raise_for_status()
        time.sleep(0.4)
        return response
    response.raise_for_status()
    return response


def search_pubmed(query: str, limit: int = PAPERS_PER_SEARCH) -> list[str]:
    data = _pubmed("esearch.fcgi", term=query, retmax=limit, sort="relevance", retmode="json").json()
    return data["esearchresult"]["idlist"]


def _text(element: Optional[ET.Element]) -> str:
    return re.sub(r"\s+", " ", "".join(element.itertext())).strip() if element is not None else ""


def parse_papers(xml: bytes) -> list[Paper]:
    papers = []
    for article in ET.fromstring(xml).findall(".//PubmedArticle"):
        abstract = " ".join(_text(a) for a in article.findall(".//Abstract/AbstractText"))
        if len(abstract) < 200:
            continue
        types = [t.text or "" for t in article.findall(".//PublicationType")]
        ranked = sorted((EVIDENCE_RANK[t], t) for t in types if t in EVIDENCE_RANK)
        year = article.findtext(".//PubDate/Year") or (article.findtext(".//PubDate/MedlineDate") or "")[:4]
        papers.append(Paper(
            pmid=article.findtext(".//PMID") or "",
            title=_text(article.find(".//ArticleTitle")),
            year=year,
            journal=article.findtext(".//Journal/Title") or "",
            kind=ranked[0][1] if ranked else "Study",
            abstract=abstract,
            doi=next((i.text or "" for i in article.findall(".//ArticleId") if i.get("IdType") == "doi"), ""),
        ))
    return papers


def fetch_papers(pmids: list[str]) -> list[Paper]:
    if not pmids:
        return []
    return parse_papers(_pubmed("efetch.fcgi", id=",".join(pmids), retmode="xml").content)


# --- Gemini steps ---------------------------------------------------------

# The doodle script's shape, plus the claim numbers each shot rests on.
# Gemini's structured output silently drops any field the schema doesn't
# list, so without this every draft came back citing nothing.
_SHOT = DOODLE_SCHEMA["properties"]["shots"]["items"]
SCRIPT_SCHEMA = {**DOODLE_SCHEMA, "properties": {**DOODLE_SCHEMA["properties"], "shots": {
    "type": "array",
    "items": {**_SHOT, "properties": {**_SHOT["properties"], "claims": {"type": "array", "items": {"type": "integer"}}},
              "required": [*_SHOT["required"], "claims"]},
}}}

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"searches": {"type": "array", "items": {"type": "string"}}},
    "required": ["searches"],
}

SEARCH_PROMPT = """We're making a one-minute explainer about this question, using only real research: {topic}

Write 3 PubMed searches that would find the papers answering it. Use the real scientific terms as well \
as the everyday ones, and search titles and abstracts with [tiab], e.g. \
("knuckle cracking"[tiab] OR "joint cavitation"[tiab]). Make one of them look for reviews \
(add AND review[pt]). Keep each one tight enough that most results are about this exact question."""

CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "quote": {"type": "string"},
                    "pmid": {"type": "string"},
                },
                "required": ["claim", "quote", "pmid"],
            },
        }
    },
    "required": ["claims"],
}

CLAIMS_PROMPT = """You are the research assistant for a science explainer about: {topic}

Below are real paper abstracts from PubMed. List up to 25 facts from them that would help a curious \
teenager understand the answer -- what happens, why, the surprising parts, what's still debated, and \
any striking numbers or experiments.

For each:
- "claim": the fact in plain English, no stronger than the paper says it. If it's from one study, say \
"one study found". If papers disagree, list both sides as separate claims.
- "quote": the sentence from the abstract that supports it, copied EXACTLY, character for character. \
Never paraphrase the quote. Never combine sentences.
- "pmid": which paper it's from.
Only facts that help answer this exact question -- skip side topics (how a habit is classified by \
psychiatrists, unrelated conditions, how the joint develops in the womb), however interesting.
Ignore papers that aren't about the question. Prefer reviews and larger studies.

PAPERS:
{papers}"""

SCRIPT_PROMPT = """Write a one-minute cartoon Short that answers: {topic}

You may ONLY state facts that are in the numbered research claims below. Every line that states a \
fact must list the claim numbers it rests on in "claims". Lines that are only a question, a joke, or \
a reaction can have an empty "claims" list. Don't add facts from memory, however sure you are. Keep \
each fact exactly as strong as its claim: "one study found", "probably", "scientists still argue".
This is about how the body works, never advice: no "you should", no treatments, no diets, no "safe" \
or "dangerous" verdicts beyond what a claim says.

RESEARCH CLAIMS:
{claims}

HOW IT SHOULD SOUND
A sharp, funny friend telling you something wild -- never a doctor or a teacher. Tell it as a story \
about your body and the people who studied it ("Scientists put a hand in an MRI scanner and pulled the \
finger."), not as a list of citations: say "a study" or "a review" in at most three lines, and only \
where how sure we are matters. The sources are listed under the video, so don't name journals. Short plain \
sentences. Contractions. Talk to "you". A dry joke or two. No "did you know", no "welcome", no \
"fascinating", no "imagine", no asking to subscribe.

SHAPE
- Shot 1: at most 8 words, about something the viewer has felt or done. Shots 2-4 turn it into a \
question that nags.
- Then the answer, one fact at a time, each making the next one necessary. Use the most surprising \
experiment or number in the claims.
- About two-thirds through, a turn ("But here's the weird part.") into the twist.
- The last line lands: it calls back to the opening and changes how the viewer sees it. It's a \
punchline, not a summary.
- 18 to 24 shots, 130-170 spoken words in total. Each shot is ONE sentence or clause of 3-14 words. \
Spell out every number as it's said aloud. No digits or symbols in narration.

""" + PICTURE_RULES + """\
PICTURES FOR A BODY VIDEO -- the most important part. Every `scene` must help the viewer SEE the \
fact in its line, using exactly one of these:
  (a) the body part doing it, big and close: "two big cartoon hands, one gently pulling the index \
finger of the other, a small yellow starburst at the knuckle"
  (b) a simple cutaway diagram: "cartoon cutaway of one finger joint, two rounded white bone ends \
inside a pale blue capsule of fluid, one round bubble appearing in the gap"
  (c) the actual experiment, literally: "a cartoon person lying in a big white MRI tube with one arm \
stretched out and a second person pulling their finger"
  (d) an everyday comparison the line makes: "a cartoon hand twisting the cap off a soda bottle, \
bubbles rushing up"
One subject, big, centered, plain light background, no busy room. NEVER a person doing something \
unrelated to the fact (knitting, gardening, typing at a desk), a generic lab, scientists in a lecture \
hall, or a crowd. If a line is about who was studied ("a study of older people"), show the body \
part being examined (an old cartoon hand being looked at through a magnifying glass), not the \
people's hobbies. If no picture can show a line, make it a host or card shot instead.
Use dots or pie only for a real quantity from the claims, never as decoration.
Title: under 60 characters, a curiosity question or claim in plain words, no emoji, no hashtags.
Description: two friendly sentences. (The sources get added automatically.) Tags: 8 short search phrases.
{fixes}"""

CHECK_SCHEMA = {
    "type": "object",
    "properties": {"passed": {"type": "boolean"}, "issues": {"type": "array", "items": {"type": "string"}}},
    "required": ["passed", "issues"],
}

CHECK_PROMPT = """You are the fact-checker for a health and science channel. Nothing unsupported may go out.

Each line of the script lists the research claims it rests on; here is every line with the exact \
quotes from the papers behind it:

{lines}

Fail it (passed=false, with specific fixable issues naming the shot number) if ANY of these is true:
- a line states a fact that its quotes don't support, or states it more strongly or more certainly \
than they do (a single study told as settled fact; "may" turned into "does"; correlation told as cause)
- a line states a fact but cites nothing
- a number is wrong, or the on-screen text disagrees with the narration
- it gives health advice, recommends or warns against a treatment, or tells people what to do
- a `scene` or `host` picture asks for writing, digits, or an exact count
Don't nitpick jokes or wording. If every fact is backed and the advice rule holds, pass it with no issues."""


def plan_searches(topic: str) -> list[str]:
    return ask(SEARCH_PROMPT.format(topic=topic), SEARCH_SCHEMA)["searches"][:4]


def find_papers(searches: list[str]) -> list[Paper]:
    pmids: list[str] = []
    for query in searches:
        try:
            found = search_pubmed(query)
        except requests.RequestException as e:
            print(f"[research] PubMed search failed ({query}): {e}")
            continue
        print(f"[research] {len(found):>2} papers for: {query}")
        pmids += [p for p in found if p not in pmids]
    papers = fetch_papers(pmids[:MAX_PAPERS * 2])
    papers.sort(key=lambda p: EVIDENCE_RANK.get(p.kind, 3))
    return papers[:MAX_PAPERS]


def _plain(text: str) -> str:
    """For comparing quotes: same words, ignoring spacing, case and quote marks."""
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", re.sub(r"[^\w'%.,;:()-]+", " ", text)).strip()


def quote_is_real(quote: str, paper: Paper) -> bool:
    quote = _plain(quote).rstrip(".")
    return len(quote) >= 25 and quote in _plain(paper.abstract)


def extract_claims(topic: str, papers: list[Paper]) -> list[Claim]:
    listing = "\n\n".join(
        f"[PMID {p.pmid}] {p.title} ({p.year}, {p.kind}, {p.journal})\n{p.abstract}" for p in papers
    )
    raw = ask(CLAIMS_PROMPT.format(topic=topic, papers=listing), CLAIMS_SCHEMA)["claims"]
    by_id = {p.pmid: p for p in papers}
    claims = []
    for item in raw:
        paper = by_id.get(str(item["pmid"]).strip())
        if paper is None or not quote_is_real(item["quote"], paper):
            print(f"[research] dropped (quote not found in the paper): {item['claim'][:90]}")
            continue
        claims.append(Claim(len(claims) + 1, item["claim"], item["quote"], paper.pmid))
    return claims


def research(topic: str) -> Research:
    searches = plan_searches(topic)
    papers = find_papers(searches)
    print(f"[research] {len(papers)} papers with abstracts")
    if len(papers) < 3:
        raise ResearchFailed(f"only {len(papers)} usable papers on {topic!r}")
    claims = extract_claims(topic, papers)
    print(f"[research] {len(claims)} claims checked word for word against their papers")
    if len(claims) < 6:
        raise ResearchFailed(f"only {len(claims)} checkable claims on {topic!r}")
    cited = {c.pmid for c in claims}
    return Research(topic, [p for p in papers if p.pmid in cited], claims)


# --- the script -----------------------------------------------------------


def _claim_list(found: Research) -> str:
    return "\n".join(
        f"{c.id}. {c.claim} [{found.paper(c.pmid).kind}, {found.paper(c.pmid).year}]" for c in found.claims
    )


def unknown_claims(script: DoodleScript, found: Research) -> list[str]:
    known = {c.id for c in found.claims}
    return [f"shot {i} cites claim {c}, which doesn't exist"
            for i, s in enumerate(script.shots, 1) for c in s.claims if c not in known]


def check_script(script: DoodleScript, found: Research) -> list[str]:
    by_id = {c.id: c for c in found.claims}
    lines = []
    for i, shot in enumerate(script.shots, 1):
        on_screen = f' [card: "{shot.text}"]' if shot.text else ""
        quotes = "; ".join(f'"{by_id[c].quote}" (PMID {by_id[c].pmid})' for c in shot.claims if c in by_id)
        lines.append(f"{i}. \"{shot.narration}\"{on_screen} [picture: {shot.kind} {shot.visual}]\n   "
                     f"sources: {quotes or 'none'}")
    result = ask(CHECK_PROMPT.format(lines="\n".join(lines)), CHECK_SCHEMA)
    return [] if result["passed"] else (result["issues"] or ["it failed the fact-check without saying why"])


def describe(script: DoodleScript, found: Research) -> str:
    sources = "\n".join(f"- {p.title} ({p.journal}, {p.year}) {p.link}" for p in found.cited_papers(script))
    return (f"{script.description}\n\nEvery fact in this video comes from published research:\n{sources}\n\n"
            "Made to explain how the body works. It isn't medical advice.")


def write_script(found: Research) -> DoodleScript:
    fixes, data = "", {}
    for draft in range(MAX_DRAFTS):
        data = ask(SCRIPT_PROMPT.format(topic=found.topic, claims=_claim_list(found), fixes=fixes), SCRIPT_SCHEMA)
        data["id"] = f"{date.today().isoformat()}-{_slug(data['title'])}"
        try:
            script = validate(data)
            notes = unknown_claims(script, found) or check_script(script, found)
        except DoodleScriptError as e:
            notes = [str(e)]
        if not notes:
            script.description = describe(script, found)
            return script
        print(f"[research] Draft {draft + 1} sent back: {'; '.join(notes)[:600]}")
        fixes = ("\nYour previous draft was rejected. Rewrite it, fixing every one of these:\n"
                 + "\n".join(f"- {n}" for n in notes)
                 + "\n\nThe previous draft:\n" + json.dumps(data.get("shots"), ensure_ascii=False))
    raise DoodleScriptRejected("no draft passed the fact-check")


def save(found: Research, script: DoodleScript, path) -> None:
    path.write_text(json.dumps({
        "topic": found.topic,
        "script": to_dict(script),
        "claims": [asdict(c) for c in found.claims],
        "papers": [asdict(p) for p in found.papers],
    }, indent=2, ensure_ascii=False))


# --- picking what to make next ---------------------------------------------
#
# Questions come from a hand-checked list (scripts_queue/topics/<track>.txt,
# used top to bottom), so the channel stays on how-the-body-works and never
# drifts into advice. Only when that runs out does Gemini suggest more.

TOPICS_DIR = ROOT_DIR / "scripts_queue" / "topics"
TOPICS_TO_TRY = 3

IDEAS_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
}

IDEAS_PROMPT = """Suggest 10 questions for one-minute cartoon Shorts about how the human body works, \
the kind people actually wonder about ("why do fingers wrinkle in water?").
Each must have real research behind it, and be about how the body works -- never advice, diets, \
supplements, diseases, treatments, or anything a viewer might try at home.
Already done, so nothing close to these:
{avoid}"""


def _topics_file(track: Track):
    return TOPICS_DIR / f"{track.key}.txt"


def waiting_topics(track: Track) -> list[str]:
    path = _topics_file(track)
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def _cross_off(track: Track, topic: str) -> None:
    path = _topics_file(track)
    if path.exists():
        lines = path.read_text().splitlines()
        path.write_text("\n".join(line for line in lines if line.strip() != topic) + "\n")


def generate_researched_script(track: Track) -> DoodleScript:
    """The next topic that has enough real evidence and gets a script past
    the fact-check. A topic is crossed off the list once it's been made, or
    once PubMed turns out not to have enough on it."""
    topics = waiting_topics(track)[:TOPICS_TO_TRY]
    if not topics:
        avoid = "\n".join(f"- {t}" for t in past_titles(track.key)) or "- (none yet)"
        topics = ask(IDEAS_PROMPT.format(avoid=avoid), IDEAS_SCHEMA)["questions"][:TOPICS_TO_TRY]
    for topic in topics:
        print(f"[{track.key}] Researching: {topic}")
        try:
            script = write_script(research(topic))
        except ResearchFailed as e:
            print(f"[{track.key}] Not enough evidence, dropping it: {e}")
            _cross_off(track, topic)
            continue
        except DoodleScriptRejected as e:
            print(f"[{track.key}] {e} -- trying another question")
            continue
        _cross_off(track, topic)
        return script
    raise DoodleScriptRejected(f"none of {len(topics)} questions produced a script that passed the fact-check")
