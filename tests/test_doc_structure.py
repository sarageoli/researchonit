import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.doc_structure import (  # noqa: E402
    collect_artifacts,
    compact_table_markdown,
    extract_paper_metadata,
    figure_captions_from_markdown,
    merge_metadata,
    section_paths,
    section_roles,
)


def chunks_from(titles, texts=None):
    texts = texts or ['text'] * len(titles)
    return [{'id': f'chunk-{i}', 'title': t, 'text': x} for i, (t, x) in enumerate(zip(titles, texts), start=1)]


def test_breadcrumbs_follow_section_numbering():
    chunks = chunks_from(['A Paper Title About Agents', 'Abstract', '1 Introduction', '2 Related Work',
                          '2.1 Memory', '2.1.1 Episodic', '3 Method', 'Overview:', 'References', 'A Appendix Stuff', 'A.1 Prompts'])
    assert section_paths(chunks) == [
        'A Paper Title About Agents', 'Abstract', '1 Introduction', '2 Related Work',
        '2 Related Work > 2.1 Memory', '2 Related Work > 2.1 Memory > 2.1.1 Episodic', '3 Method',
        '3 Method > Overview:', 'References', 'A Appendix Stuff', 'A Appendix Stuff > A.1 Prompts',
    ]


def test_ieee_roman_sections_nest_letter_subsections():
    chunks = chunks_from(['Title Of An IEEE Paper', 'I. INTRODUCTION', 'II. RELATED WORK', 'A. Guardrails', 'B. Firewalls'])
    assert section_paths(chunks)[3:] == ['II. RELATED WORK > A. Guardrails', 'II. RELATED WORK > B. Firewalls']


def test_roles_exclude_references_checklist_and_mark_appendix():
    chunks = chunks_from(['A Paper Title About Agents', 'Abstract', '1 Introduction', 'Acknowledgments', 'References',
                          'A Extra Experiments', 'NeurIPS Paper Checklist', '1. Claims'])
    assert section_roles(chunks) == ['front_matter', 'abstract', 'body', 'acknowledgements', 'references',
                                     'appendix', 'checklist', 'checklist']


def test_metadata_title_skips_author_lines_and_footnote_marks():
    chunks = chunks_from(['Front Matter', 'Qianlong Lan, Anuj Kaul', 'THE COGNITIVE FIREWALL: SECURING AGENTS ∗', 'Abstract'],
                         ['', 'eBay Inc', '', 'We study...'])
    meta = extract_paper_metadata('cognitiveFirewall', chunks, 'arXiv:2510.12345v1 [cs.CR] 1 Oct 2025')
    assert meta['title'] == 'The Cognitive Firewall: Securing Agents'
    assert meta['year'] == 2025
    assert meta['arxiv_id'] == '2510.12345'


def test_merge_metadata_prefers_later_non_empty_values():
    merged = merge_metadata({'title': 'heuristic', 'year': 2019}, {'title': '', 'year': 2024}, {'authors': ['A B']})
    assert merged == {'title': 'heuristic', 'year': 2024, 'authors': ['A B']}


def test_figure_captions_recovered_from_markdown_by_position():
    md = '\n'.join(['intro', '<!-- image -->', '', '- (a) panel', 'Figure 1: First figure.', 'text',
                    'Figure 2: Second figure.', '', '<!-- image -->', 'more'])
    assert figure_captions_from_markdown(md, 3) == ['Figure 1: First figure.', 'Figure 2: Second figure.', '']


def test_collect_artifacts_uses_table_text_caption_and_owner_section():
    chunks = chunks_from(['Title Of The Paper Here', '4 Results'])
    chunks[1]['tables'] = ['table-1']
    document = {'tables': [{'id': 'table-1', 'captions': [], 'text': 'Table 3: Main results\n\n| a |\n|---|\n| 1 |'}],
                'figures': []}
    table = collect_artifacts(document, chunks)['tables'][0]
    assert table['caption'] == 'Table 3: Main results'
    assert table['number'] == '3'
    assert table['section'] == '4 Results'
    assert table['markdown'].startswith('| a |')


def test_compact_table_markdown_collapses_padding_and_repeated_rows():
    md = '|  a   |  b  |\n|------|-----|\n|  a   |  b  |\n|  1   |  2  |'
    assert compact_table_markdown(md) == '| a | b |\n|---|---|\n| a | b |\n| 1 | 2 |'
