import json
from unittest.mock import patch

import pytest

from pipeline import research
from pipeline.doodle_script import DoodleScriptRejected

ABSTRACT = ("Knuckle cracking is a common habit. The cracking sound is caused by the rapid formation of a "
            "cavity inside the joint. No association with hand osteoarthritis was found in this study. "
            "We studied two hundred and fifteen people who did and did not crack their knuckles.")

XML = f"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
<Journal><Title>J Hands</Title></Journal><ArticleTitle>Knuckle <i>cracking</i> and arthritis.</ArticleTitle>
<Abstract><AbstractText Label="A">{ABSTRACT[:40]}</AbstractText><AbstractText>{ABSTRACT[40:]}</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Journal Article</PublicationType><PublicationType>Review</PublicationType></PublicationTypeList>
</Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/x</ArticleId></ArticleIdList></PubmedData>
</PubmedArticle><PubmedArticle><MedlineCitation><PMID>222</PMID><Article><ArticleTitle>No abstract</ArticleTitle>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>""".encode()

PAPER = research.Paper("111", "Knuckle cracking and arthritis.", "2011", "J Hands", "Review", ABSTRACT, "10.1/x")


def test_pubmed_papers_are_read_and_ones_without_abstracts_dropped():
    [paper] = research.parse_papers(XML)
    assert (paper.pmid, paper.kind, paper.doi, paper.title) == ("111", "Review", "10.1/x", "Knuckle cracking and arthritis.")
    assert "rapid formation" in paper.abstract and paper.link == "https://doi.org/10.1/x"


@pytest.mark.parametrize("quote, real", [
    ("The cracking sound is caused by the rapid formation of a cavity inside the joint.", True),
    ("the  cracking sound is caused by the RAPID formation of a cavity inside the joint", True),
    ("The cracking sound is caused by bubbles bursting inside the joint.", False),  # paraphrased
    ("Knuckle cracking.", False),  # too short to mean anything
])
def test_only_word_for_word_quotes_count(quote, real):
    assert research.quote_is_real(quote, PAPER) is real


def test_claims_with_made_up_quotes_are_thrown_away():
    raw = {"claims": [
        {"claim": "real", "quote": "No association with hand osteoarthritis was found in this study.", "pmid": "111"},
        {"claim": "invented", "quote": "Cracking your knuckles makes your fingers longer over time.", "pmid": "111"},
        {"claim": "wrong paper", "quote": "Knuckle cracking is a common habit and it happens a lot.", "pmid": "999"},
    ]}
    with patch.object(research, "ask", return_value=raw):
        claims = research.extract_claims("t", [PAPER])
    assert [c.claim for c in claims] == ["real"] and claims[0].id == 1


def _shot(n, claims):
    return {"narration": "this is a line that says something fun", "kind": "card" if n % 3 == 0 else "scene",
            "visual": "a scene", "text": "x", "claims": claims}


def _draft(cite):
    shots = [_shot(n, [cite] if n == 2 else []) for n in range(20)]
    return {"title": "Why Knuckles Crack", "description": "Fun.", "tags": ["a"], "shots": shots}


FOUND = research.Research("t", [PAPER], [research.Claim(1, "c", "q", "111")])


def test_script_citing_a_claim_that_does_not_exist_is_sent_back():
    replies = iter([_draft(7), _draft(1), {"passed": True, "issues": []}])
    with patch.object(research, "ask", side_effect=lambda *a, **k: next(replies)):
        script = research.write_script(FOUND)
    assert script.shots[2].claims == [1]
    assert "Every fact in this video comes from published research" in script.description
    assert "https://doi.org/10.1/x" in script.description and "isn't medical advice" in script.description


def test_script_that_never_passes_the_fact_check_is_not_made():
    def reply(prompt, schema, *a):
        return {"passed": False, "issues": ["shot 2 overstates it"]} if schema is research.CHECK_SCHEMA else _draft(1)
    with patch.object(research, "ask", side_effect=reply):
        with pytest.raises(DoodleScriptRejected):
            research.write_script(FOUND)


def test_fact_check_sees_the_quotes_and_lines_with_no_source():
    seen = {}
    with patch.object(research, "ask", side_effect=lambda p, s: seen.setdefault("p", p) and {"passed": True, "issues": []}):
        script = research.validate({**_draft(1), "id": "x"})
        research.check_script(script, FOUND)
    assert '"q" (PMID 111)' in seen["p"] and "sources: none" in seen["p"]


def test_too_little_evidence_stops_early():
    with patch.object(research, "plan_searches", return_value=["q"]), \
         patch.object(research, "find_papers", return_value=[PAPER]):
        with pytest.raises(research.ResearchFailed):
            research.research("t")


def test_saved_research_round_trips(tmp_path):
    script = research.validate({**_draft(1), "id": "x"})
    research.save(FOUND, script, tmp_path / "r.json")
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["claims"][0]["quote"] == "q" and saved["script"]["shots"][2]["claims"] == [1]


def test_the_writer_is_asked_for_claim_numbers():
    shot = research.SCRIPT_SCHEMA["properties"]["shots"]["items"]
    assert "claims" in shot["properties"] and "claims" in shot["required"]
    from pipeline.doodle_script import SCRIPT_SCHEMA as doodle
    assert "claims" not in doodle["properties"]["shots"]["items"]["properties"]  # Fun By Math unchanged



from pipeline.config import TRACKS as _TRACKS
BODY = _TRACKS["body_science"]


def test_topics_come_from_the_list_and_get_crossed_off(tmp_path):
    (tmp_path / "body_science.txt").write_text("# comment\nThin evidence?\nRejected?\nGood one?\nLater?\n")
    script = research.validate({**_draft(1), "id": "x"})

    def fake_write(found):
        if found.topic == "Rejected?":
            raise DoodleScriptRejected("nope")
        return script

    def fake_research(topic):
        if topic == "Thin evidence?":
            raise research.ResearchFailed("2 papers")
        return research.Research(topic, [PAPER], [])

    with patch.object(research, "TOPICS_DIR", tmp_path), patch.object(research, "research", fake_research), \
         patch.object(research, "write_script", fake_write):
        assert research.generate_researched_script(BODY) is script
        assert research.waiting_topics(BODY) == ["Rejected?", "Later?"]  # rejected stays for another day


def test_gemini_suggests_questions_once_the_list_runs_out(tmp_path):
    script = research.validate({**_draft(1), "id": "x"})
    with patch.object(research, "TOPICS_DIR", tmp_path), patch.object(research, "past_titles", return_value=["Old"]), \
         patch.object(research, "ask", return_value={"questions": ["Why do we yawn?"]}) as ask, \
         patch.object(research, "research", return_value=FOUND), patch.object(research, "write_script", return_value=script):
        assert research.generate_researched_script(BODY) is script
    assert "- Old" in ask.call_args.args[0]


def test_fleshy_facts_is_researched_and_fun_by_math_is_not():
    from pipeline.config import TRACKS
    assert TRACKS["body_science"].researched and not TRACKS["math_explainers"].researched
    assert research.waiting_topics(TRACKS["body_science"])[0].startswith("Why")
