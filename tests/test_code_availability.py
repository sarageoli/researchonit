import json

import pytest

from scripts import code_availability as ca
from scripts import summarization


def doc(*texts, roles=None):
    roles = roles or ['body'] * len(texts)
    return {'_chunks': [{'text': t, 'path': f'Section {i}', 'role': r} for i, (t, r) in enumerate(zip(texts, roles))]}


@pytest.mark.parametrize('text, released', [
    ('Our code is publicly available at https://github.com/acme/tool.', ['https://github.com/acme/tool']),
    ('We release the implementation at https://github.com/acme/impl to support future work.', ['https://github.com/acme/impl']),
    ('Code: https://github.com/acme/short', ['https://github.com/acme/short']),
    ('The code is available at https://gitlab.com/acme/x.', ['https://gitlab.com/acme/x']),
    # other people's open-source work is not the authors' release
    ('We evaluated PromptArmor using their open-source evaluator https://github.com/other/promptarmor in Section 5.', []),
    ('We build on the open-source language model at https://huggingface.co/meta/llama in all experiments here.', []),
])
def test_release_detection(text, released):
    filler = 'Intro text without links. ' * 3  # keep the link out of the first-page fallback
    evidence = ca.find_code_availability(doc(filler, filler, filler, text))
    assert [r['url'] for r in evidence['released']] == released


def test_first_page_link_counts_as_the_authors_and_references_are_ignored():
    evidence = ca.find_code_availability(doc(
        'AgentX: a framework. https://github.com/acme/agentx', 'Body.',
        'Z. Liu, Y. Wu. Other. 2024. https://github.com/other/cited', roles=['front_matter', 'body', 'references']))
    assert [r['url'] for r in evidence['released']] == ['https://github.com/acme/agentx']
    assert evidence['other_links'] == []


def test_statements_and_not_found():
    will = ca.find_code_availability(doc('Our code will be released upon acceptance.'))
    assert ca.statement(will).startswith('The paper states: "Our code will be released upon acceptance."')
    assert ca.statement(ca.find_code_availability(doc('Nothing about software here.'))) == ca.NOT_FOUND
    assert 'NOT' not in ca.evidence_block(ca.find_code_availability(doc('No links.')))  # plain wording for the model


def test_ensure_in_summary_fills_structured_and_prose():
    evidence = {'released': [{'url': 'https://github.com/acme/x', 'sentence': '', 'section': 'Abstract'}],
                'statements': [], 'other_links': []}
    _, structured, changed = ca.ensure_in_summary('structured_full', '', {'bibliographic': {'code_url': ''}, 'code_availability': ''}, evidence)
    assert changed and structured['code_availability'].startswith('Code released by the authors: https://github.com/acme/x')
    assert structured['bibliographic']['code_url'] == 'https://github.com/acme/x'

    prose = '# Title\n\nIntro.\n\n## Research problem\nText.'
    text, _, changed = ca.ensure_in_summary('narrative', prose, {}, evidence)
    assert changed and text.index('## Code availability') < text.index('## Research problem')

    already = '# T\n\n## Code availability\nThe code is available at github.com/a/b.'
    assert ca.ensure_in_summary('narrative', already, {}, evidence) == (already, {}, False)


def test_every_structured_kind_has_the_field():
    for kind, schema in summarization.SUMMARY_KIND_REGISTRY.items():
        if schema is not None:
            assert 'code_availability' in schema.model_fields, kind


def test_full_context_prompt_has_evidence_and_result_is_filled(monkeypatch):
    seen = {}

    def fake_chat(messages, model, **kwargs):
        seen['prompt'] = messages[1]['content']
        return json.dumps({'title': 'T', 'summary': 'A summary.'}), model

    monkeypatch.setattr(summarization, 'chat_with_fallbacks', fake_chat)
    document = {'_doc_id': 'p', '_metadata': {}, '_artifacts': {'tables': [], 'figures': []},
                '_chunks': [{'text': 'We release our code at https://github.com/acme/p for everyone.', 'path': 'Abstract', 'role': 'abstract'}]}
    result = summarization.summarize_document_full_context(document, model='gemini:gemini-3.8-flash', summary_kind='brief')
    assert 'CODE AVAILABILITY EVIDENCE' in seen['prompt'] and 'https://github.com/acme/p' in seen['prompt']
    assert 'Code availability is required' in seen['prompt']
    assert result['structured']['code_availability'].startswith('Code released by the authors: https://github.com/acme/p')
