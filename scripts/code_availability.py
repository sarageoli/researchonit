"""Code availability, found in the paper text without an LLM.

Every summary kind must say whether the authors released code. The model is
given the evidence found here (repository links and release statements,
outside the reference list) and, if a summary still says nothing, the
statement is filled in from the same evidence. ``backfill`` applies this to
summaries generated before the rule existed.

    uv run python -m scripts.code_availability            # backfill existing summaries
    uv run python -m scripts.code_availability --check    # report only
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.doc_structure import EXCLUDED_ROLES  # noqa: E402

_REPO_URL = re.compile(r'https?://(?:www\.)?(?:github\.com|gitlab\.com|huggingface\.co|zenodo\.org|bitbucket\.org|osf\.io|'
                       r'[\w-]+\.github\.io)/?[^\s)\]>"\'`,;]*', re.I)
# The authors' own release: "our code is available at", "we release", "will be open-sourced".
_ARTIFACT = r'(?:code|implementation|source code|repository|dataset|benchmark|tool|toolkit|framework|library|artifacts?|demo)'
_RELEASE = re.compile(
    # "we release / open-source / make available our code"
    rf'\b(?:we|our team)\b[^.]{{0,40}}?\b(?:release|open[- ]?sourc|make|made|publish|provide|share)\w*\b[^.]{{0,60}}?\b{_ARTIFACT}\b'
    # "our code is (publicly) available / will be released"
    rf'|\bour\s+(?:\w+\s+){{0,3}}?{_ARTIFACT}\b[^.]{{0,60}}?\b(?:is|are|will be|has been|have been)\s+(?:made\s+)?'
    r'(?:publicly\s+|openly\s+|freely\s+)?(?:available|released|open[- ]?sourced|accessible)\b'
    # "code is available at https://..." (passive, with a link right after)
    rf'|\b{_ARTIFACT}\b[^.]{{0,40}}?\b(?:is|are|will be)\s+(?:made\s+)?(?:publicly\s+)?(?:available|released|accessible)\s+(?:at|on|via|from)\b'
    # a bare "Code: https://..." / "Project page: https://..."
    r'|\b(?:code|project page|repository|github)\s*[:\-]\s*https?://', re.I)
_NOT_RELEASED = re.compile(
    r'\b(?:code|implementation|dataset|model)s?\b[^.]{0,60}?\b(?:not|never)\s+(?:be\s+)?(?:publicly\s+)?'
    r'(?:available|released|shared|disclosed)\b|\bupon (?:request|acceptance|publication)\b', re.I)
_SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z(\[])')

CODE_MENTION = re.compile(
    r'github\.com|gitlab|huggingface\.co|zenodo|code[^.\n]{0,40}(?:available|released|open[- ]?sourc)|'
    r'open[- ]source(?:d)? (?:code|implementation)|(?:not|no) (?:publicly )?(?:released|available)|'
    r'code availability|repository|code (?:is|was) not', re.I)
NOT_FOUND = 'No code repository or release statement was found in the paper text.'


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_END.split(' '.join(text.split())) if s.strip()]


def find_code_availability(document: dict) -> Dict[str, Any]:
    """Evidence about code release in the paper (references excluded):
    ``released``: [{url, sentence, section}] links the authors present as
    theirs; ``statements``: release / non-release sentences without a link;
    ``other_links``: repository links mentioned in passing (other people's)."""
    released: List[dict] = []
    statements: List[dict] = []
    other: List[str] = []
    seen_urls: set = set()
    for chunk in document.get('_chunks', []):
        if chunk.get('role') in EXCLUDED_ROLES or not chunk.get('text'):
            continue
        section = chunk.get('path') or chunk.get('title', '')
        for sentence in _sentences(chunk['text']):
            urls = [u.rstrip('.') for u in _REPO_URL.findall(sentence)]
            own = bool(_RELEASE.search(sentence))
            negative = bool(_NOT_RELEASED.search(sentence))
            for url in urls:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                if own and not negative:
                    released.append({'url': url, 'sentence': sentence[:400], 'section': section})
                else:
                    other.append(url)
            if not urls and (own or negative) and len(statements) < 3:
                statements.append({'sentence': sentence[:400], 'section': section, 'negative': negative})
    # A link on the first page (title footnote / abstract) is almost always the authors' own.
    if not released and other:
        early = [c for c in document.get('_chunks', []) if c.get('role') not in EXCLUDED_ROLES and c.get('text')][:3]
        url = next((u.rstrip('.') for c in early for u in _REPO_URL.findall(c['text']) if u.rstrip('.') in other), None)
        if url:
            chunk = next(c for c in early if url in c['text'])
            released.append({'url': url, 'sentence': '', 'section': chunk.get('path') or chunk.get('title', '')})
            other.remove(url)
    return {'released': released, 'statements': statements, 'other_links': other[:5]}


def evidence_block(evidence: Dict[str, Any]) -> str:
    """The evidence as a prompt block for the summary model."""
    lines = []
    for item in evidence['released']:
        lines.append(f"- Released by the authors: {item['url']}" + (f" — \"{item['sentence']}\"" if item['sentence'] else '')
                     + (f" ({item['section']})" if item['section'] else ''))
    for item in evidence['statements']:
        lines.append(f"- Statement: \"{item['sentence']}\" ({item['section']})")
    if evidence['other_links']:
        lines.append('- Other repository links mentioned (probably other people\'s work, do not present as the authors\' code): '
                     + ', '.join(evidence['other_links']))
    if not lines:
        lines.append('- ' + NOT_FOUND)
    return 'CODE AVAILABILITY EVIDENCE (found automatically in the paper text)\n<<<\n' + '\n'.join(lines) + '\n>>>'


def statement(evidence: Dict[str, Any]) -> str:
    """One sentence for summaries that say nothing about code."""
    if evidence['released']:
        links = ', '.join(dict.fromkeys(item['url'] for item in evidence['released']))
        where = evidence['released'][0]['section']
        return f'Code released by the authors: {links}' + (f' (stated in "{where}").' if where else '.')
    if evidence['statements']:
        item = evidence['statements'][0]
        text = f'The paper states: "{item["sentence"]}"' + (f' ({item["section"]}).' if item['section'] else '')
        if evidence['other_links'] and not item.get('negative'):
            text += f' Repository links in the paper: {", ".join(evidence["other_links"][:2])}.'
        return text
    return NOT_FOUND


def mentions_code(text: str) -> bool:
    return bool(CODE_MENTION.search(text or ''))


def ensure_in_summary(kind: str, raw_text: str, structured: Dict[str, Any], evidence: Dict[str, Any]) -> tuple[str, Dict[str, Any], bool]:
    """Make sure the summary states code availability. Returns
    (raw_text, structured, changed). Structured kinds get their
    ``code_availability`` field (and ``bibliographic.code_url``) filled;
    prose gets a "Code availability" section after the title."""
    changed = False
    if structured:
        if not str(structured.get('code_availability') or '').strip():
            structured['code_availability'] = statement(evidence)
            changed = True
        biblio = structured.get('bibliographic')
        if isinstance(biblio, dict) and not biblio.get('code_url') and evidence['released']:
            biblio['code_url'] = evidence['released'][0]['url']
            changed = True
        return raw_text, structured, changed
    if mentions_code(raw_text):
        return raw_text, structured, False
    section = f'## Code availability\n{statement(evidence)}\n\n'
    match = re.search(r'^## ', raw_text, re.M)
    raw_text = raw_text[:match.start()] + section + raw_text[match.start():] if match else raw_text.rstrip() + '\n\n' + section
    return raw_text, structured, True


# ----------------------------------------------------------------------
# Backfill of existing summaries (no LLM)
# ----------------------------------------------------------------------


def summary_has_code(data: dict) -> bool:
    s = data.get('structured') or {}
    if isinstance(s, dict) and s:
        return bool(str(s.get('code_availability') or '').strip())
    return mentions_code(data.get('raw_text', ''))


def backfill(check_only: bool = False, output_dir: Path = ROOT_DIR / 'output') -> List[dict]:
    """Add code availability to generated summaries that lack it; their
    Markdown exports are refreshed. Notes in the shared bib are not touched."""
    from scripts.embedding_stage import load_document
    from scripts.fileio import atomic_write_text
    from scripts.summarization import export_summary_markdown, structured_to_text

    report = []
    for path in sorted(output_dir.glob('*/*/processed/summaries/*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        if summary_has_code(data):
            continue
        document = load_document(str(path.parents[1] / 'document.json'))
        evidence = find_code_availability(document)
        entry = {'paper': path.parents[2].name, 'kind': data.get('kind') or path.stem, 'statement': statement(evidence)}
        report.append(entry)
        if check_only:
            continue
        structured = data.get('structured') or {}
        raw_text, structured, changed = ensure_in_summary(entry['kind'], data.get('raw_text', ''), structured, evidence)
        if not changed:
            continue
        data['structured'] = structured
        data['raw_text'] = structured_to_text(structured) if structured else raw_text
        data['code_availability_backfilled'] = True
        atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))
        exported = sorted(path.parents[1].glob(f"*_{entry['kind']}.md"))
        if exported:
            export_summary_markdown(data, entry['kind'], document, str(exported[0]))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='Add code availability to generated summaries that lack it (no LLM).')
    parser.add_argument('--check', action='store_true', help='Only report the summaries that lack it.')
    args = parser.parse_args()
    report = backfill(check_only=args.check)
    for item in report:
        print(f"{item['paper']:<45} {item['kind']:<16} {item['statement'][:110]}")
    verb = 'lack' if args.check else 'updated:'
    print(f'{len(report)} summaries {verb} code availability.' if args.check else f'{len(report)} summaries updated.')


if __name__ == '__main__':
    main()
