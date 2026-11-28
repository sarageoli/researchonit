"""Paper-level structure helpers shared by the parser, embedder and summarizer.

Everything here works on the files Docling already produced (``article.md``,
``chunks.json``, ``document.json``), so existing articles can be re-indexed
without re-running Docling. No third-party dependencies.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# ----------------------------------------------------------------------
# Identity
# ----------------------------------------------------------------------


def pdf_sha256(path: str | Path) -> str:
    """SHA-256 of the PDF bytes: the single content identity of a paper."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize_title(title: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', (title or '').lower()).strip()


# ----------------------------------------------------------------------
# Section roles and hierarchy
# ----------------------------------------------------------------------

ROLE_BODY = 'body'
ROLE_FRONT = 'front_matter'
ROLE_ABSTRACT = 'abstract'
ROLE_APPENDIX = 'appendix'
ROLE_REFERENCES = 'references'
ROLE_CHECKLIST = 'checklist'
ROLE_ACK = 'acknowledgements'

# Roles that are never embedded nor sent to the summarizer.
EXCLUDED_ROLES = frozenset({ROLE_REFERENCES, ROLE_CHECKLIST, ROLE_ACK})

_NUMBER_PREFIX = re.compile(
    r'^\s*(?P<num>(?:[A-Z]|\d+)(?:\.\d+)*|[IVX]+)(?:\.(?=\s))?\s+(?P<rest>\S.*)$'
)
_REFERENCES = re.compile(r'^(references|bibliography|works cited|literature cited)\b', re.I)
_CHECKLIST = re.compile(r'(paper checklist|reproducibility checklist|neurips .*checklist|^checklist$)', re.I)
_ACK = re.compile(r'^(acknowledge?ments?|acknowledgement)\b', re.I)
_APPENDIX = re.compile(r'^(appendix|appendices|supplementary material|technical appendices)\b', re.I)
_ABSTRACT = re.compile(r'^abstract\b', re.I)
_FRONT = re.compile(r'^(front matter|keywords|acm ?reference format|ccs concepts|contents)\b', re.I)


def _strip_number(title: str) -> tuple[Optional[str], str]:
    match = _NUMBER_PREFIX.match(title or '')
    if not match:
        return None, (title or '').strip()
    return match.group('num'), match.group('rest').strip()


def _is_numbered(title: str) -> bool:
    """Numbered heading ("2.1 X", "IV. X", "A. X"); a bare leading capital
    ("A Paper Title") does not count."""
    num, _bare = _strip_number(title)
    if num is None:
        return False
    return not (len(num) == 1 and num.isalpha() and not re.match(r'^[A-Z][.]', title.strip()))


def section_roles(chunks: List[Dict[str, Any]]) -> List[str]:
    """Assign a role to every chunk using its title and its position.

    Everything after "References" is appendix (prompt examples, extra
    tables...) unless it is a checklist; everything after a paper checklist
    heading is checklist.
    """
    roles: List[str] = []
    after_references = False
    in_checklist = False
    seen_body = False
    for chunk in chunks:
        title = str(chunk.get('title', ''))
        _num, bare = _strip_number(title)
        if not _is_numbered(title):
            _num = None
        if _CHECKLIST.search(bare):
            in_checklist = True
        if in_checklist:
            roles.append(ROLE_CHECKLIST)
            continue
        if _REFERENCES.match(bare):
            after_references = True
            roles.append(ROLE_REFERENCES)
            continue
        if _ACK.match(bare):
            roles.append(ROLE_ACK)
            continue
        if after_references or _APPENDIX.match(bare):
            after_references = after_references or bool(_APPENDIX.match(bare))
            roles.append(ROLE_APPENDIX)
            continue
        if _ABSTRACT.match(bare):
            roles.append(ROLE_ABSTRACT)
            seen_body = True
            continue
        if not seen_body and (_FRONT.match(bare) or _num is None and len(roles) < 3 and not chunk.get('text')):
            roles.append(ROLE_FRONT)
            continue
        if _FRONT.match(bare):
            roles.append(ROLE_FRONT)
            continue
        seen_body = True
        roles.append(ROLE_BODY)
    # An unnumbered first chunk is the paper title block.
    if roles and roles[0] == ROLE_BODY and not _is_numbered(str(chunks[0].get('title', ''))):
        roles[0] = ROLE_FRONT
    return roles


def _level_of(num: Optional[str], top_is_roman: bool) -> Optional[int]:
    if num is None:
        return None
    if top_is_roman and re.fullmatch(r'[IVX]+', num):
        return 1
    if re.fullmatch(r'[A-Z]', num):
        # IEEE style: "A." under a roman section; otherwise an appendix letter.
        return 2 if top_is_roman else 1
    return num.count('.') + 1


def section_paths(chunks: List[Dict[str, Any]]) -> List[str]:
    """Breadcrumb ("2 Related Work > 2.1 Memory") for every chunk.

    Docling emits every heading at the same level, so the hierarchy is
    rebuilt from section numbering (1 / 1.2 / 1.2.3, I. / A., A / A.1).
    Unnumbered headings are nested under the current numbered section when
    they look like paragraph headings (end with ':' or are short).
    """
    roman_tops = sum(
        1 for chunk in chunks
        if re.match(r'^\s*[IVX]+\.\s', str(chunk.get('title', '')))
    )
    top_is_roman = roman_tops >= 2
    roles = section_roles(chunks)
    stack: List[tuple[int, str]] = []
    paths: List[str] = []
    for chunk, role in zip(chunks, roles):
        title = re.sub(r'\s+', ' ', str(chunk.get('title', '') or 'Untitled Section')).strip()
        num, _bare = _strip_number(title)
        if num and re.fullmatch(r'[A-Z]', num) and not re.match(r'^\s*[A-Z]\.\s', title) and role != ROLE_APPENDIX:
            num = None  # "A Paper Title..." is not appendix section A
        level = _level_of(num, top_is_roman)
        if level is None:
            structural = any(
                rx.match(title) for rx in (_REFERENCES, _ACK, _APPENDIX, _FRONT, _ABSTRACT)
            ) or _CHECKLIST.search(title)
            if stack and not structural and (title.endswith(':') or len(title) <= 40):
                paths.append(' > '.join([t for _, t in stack] + [title]))
            else:
                stack = []
                paths.append(title)
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        paths.append(' > '.join(t for _, t in stack))
    return paths


# ----------------------------------------------------------------------
# Paper metadata
# ----------------------------------------------------------------------

_NUMBERED_HEADING = re.compile(r'^\s*(\d+(\.\d+)*\.?|[IVX]+\.)\s')
_SKIP_TITLE = re.compile(
    r'^(note:|front matter|abstract|introduction|\d+\.?\s+introduction|i\.\s+introduction|keywords|acm ?reference format)',
    re.I,
)
_YEAR = re.compile(r'\b(19[89]\d|20[0-3]\d)\b')
_ARXIV_STAMP = re.compile(r'arXiv:\s*(\d{4})\.(\d{4,5})(?:v\d+)?\s*\[[A-Za-z.\-]+\]')
_ARXIV_FILENAME = re.compile(r'^(\d{4})\.(\d{4,5})(v\d+)?$')
_DOI = re.compile(r'\b(10\.\d{4,9}/[^\s"<>]+[^\s"<>.,;)])')
_URL = re.compile(r'https?://(?:github\.com|gitlab\.com|huggingface\.co|zenodo\.org)/[^\s)\]>"]+', re.I)


def _looks_like_names(text: str) -> bool:
    if any(symbol in text for symbol in ('†', '*', '∗', '‡', '@', '♣', '♢')):
        return True
    words = text.split()
    if len(words) < 3:
        return True
    parts = [part.strip() for part in text.split(',') if part.strip()]
    if len(parts) >= 2 and all(len(part.split()) <= 4 and part[:1].isupper() for part in parts):
        return True
    return False


def _pretty_title(title: str) -> str:
    title = re.sub(r'\s+', ' ', title).strip()
    letters = [c for c in title if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8:
        small = {'a', 'an', 'and', 'as', 'at', 'by', 'for', 'from', 'in', 'of', 'on', 'or', 'the', 'to', 'via', 'with'}
        words = title.lower().split(' ')
        title = ' '.join(
            word if (i and word in small) else word[:1].upper() + word[1:]
            for i, word in enumerate(words)
        )
    return title


def guess_title(chunks: List[Dict[str, Any]], fallback: str) -> str:
    for chunk in chunks[:4]:
        candidate = re.sub(r'[\s∗*†‡,\d]+$', '', str(chunk.get('title', ''))).strip()
        if (
            not candidate or _NUMBERED_HEADING.match(candidate) or _SKIP_TITLE.match(candidate)
            or _looks_like_names(candidate) or len(candidate) < 12
        ):
            continue
        return _pretty_title(candidate)
    return fallback


def guess_authors(chunks: List[Dict[str, Any]], max_authors: int = 15) -> List[str]:
    """Best-effort author list from the front matter text (may be empty)."""
    for chunk in chunks[:3]:
        text = str(chunk.get('text', ''))[:600]
        if not text:
            continue
        first_block = text.split('\n\n')[0]
        first_block = re.sub(r'[\d†‡*∗,]+(?=\s|,|$)', ',', first_block)
        parts = [p.strip(' ,;') for p in re.split(r',|\band\b|;', first_block)]
        names = [
            p for p in parts
            if 2 <= len(p.split()) <= 4
            and all(w[:1].isupper() for w in p.split())
            and not re.search(r'(universit|institute|lab|school|college|inc\b|corp|research|department)', p, re.I)
        ]
        if len(names) >= 1:
            return names[:max_authors]
    return []


def _front_region(chunks: List[Dict[str, Any]], article_md: str) -> str:
    """Front matter + abstract text: where the publication year is printed."""
    parts: List[str] = []
    for chunk in chunks[:6]:
        number, bare = _strip_number(str(chunk.get('title', '')))
        if number is not None or re.match(r'^introduction', bare, re.I):
            break
        parts.append(str(chunk.get('title', '')) + '\n' + str(chunk.get('text', '')))
    return '\n'.join(parts) + '\n' + article_md[:2500]


def guess_year(article_md: str, doc_id: str, chunks: Optional[List[Dict[str, Any]]] = None) -> Optional[int]:
    filename_arxiv = _ARXIV_FILENAME.match(doc_id)
    if filename_arxiv:
        return 2000 + int(filename_arxiv.group(1)[:2])
    stamp = _ARXIV_STAMP.search(article_md)
    if stamp:
        return 2000 + int(stamp.group(1)[:2])
    this_year = datetime.now().year
    years = [int(y) for y in _YEAR.findall(_front_region(chunks or [], article_md)) if int(y) <= this_year]
    return max(years) if years else None


def extract_paper_metadata(
    doc_id: str,
    chunks: List[Dict[str, Any]],
    article_md: str = '',
) -> Dict[str, Any]:
    arxiv = _ARXIV_FILENAME.match(doc_id) or _ARXIV_STAMP.search(article_md)
    doi = _DOI.search(article_md[:20000])
    code_urls = list(dict.fromkeys(m.group(0).rstrip('.') for m in _URL.finditer(article_md)))[:5]
    return {
        'doc_id': doc_id,
        'title': guess_title(chunks, doc_id),
        'authors': guess_authors(chunks),
        'year': guess_year(article_md, doc_id, chunks),
        'arxiv_id': f'{arxiv.group(1)}.{arxiv.group(2)}' if arxiv else None,
        'doi': doi.group(1) if doi else None,
        'code_urls': code_urls,
    }


# ----------------------------------------------------------------------
# Tables and figures
# ----------------------------------------------------------------------

_TABLE_CAPTION = re.compile(r'^\s*(table|tab\.)\s*([0-9IVX]+|[A-Z]\.?\d+)\s*[:.]', re.I)
_FIGURE_CAPTION = re.compile(r'^\s*(figure|fig\.)\s*([0-9]+|[A-Z]\.?\d+)\s*[:.]', re.I)
_IMAGE_PLACEHOLDER = '<!-- image -->'


def _caption_number(match: re.Match) -> str:
    return match.group(2).rstrip('.')


def table_caption(table: Dict[str, Any]) -> str:
    captions = [c for c in table.get('captions') or [] if c]
    if captions:
        return ' '.join(captions).strip()
    first_line = str(table.get('text') or '').strip().split('\n', 1)[0]
    return first_line.strip() if _TABLE_CAPTION.match(first_line) else ''


def table_body(table: Dict[str, Any]) -> str:
    """Table markdown without its leading caption line."""
    text = str(table.get('text') or '').strip()
    first, _, rest = text.partition('\n')
    if _TABLE_CAPTION.match(first):
        text = rest.strip()
    return text


def compact_table_markdown(markdown: str, max_chars: int = 1500) -> str:
    """Shrink Docling's padded markdown tables for prompts/embeddings."""
    lines: List[str] = []
    previous = None
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith('|'):
            cells = [re.sub(r'\s+', ' ', c).strip() for c in line.strip('|').split('|')]
            if all(re.fullmatch(r':?-+:?', c or '-') for c in cells):
                line = '|' + '|'.join('---' for _ in cells) + '|'
            else:
                line = '| ' + ' | '.join(cells) + ' |'
        if line == previous:  # Docling repeats multi-row headers
            continue
        previous = line
        lines.append(line)
    compact = '\n'.join(lines)
    if len(compact) > max_chars:
        compact = compact[:max_chars].rsplit('\n', 1)[0] + '\n| … (truncated) |'
    return compact


def figure_captions_from_markdown(article_md: str, figure_count: int) -> List[str]:
    """Map the k-th ``<!-- image -->`` placeholder to its caption.

    Docling exports figures in document order, so the k-th placeholder is
    figure-k. Its caption is the nearest unassigned "Figure N:" paragraph
    within a few lines (captions may precede or follow the image).
    """
    lines = article_md.splitlines()
    images = [i for i, line in enumerate(lines) if line.strip() == _IMAGE_PLACEHOLDER]
    captions = [i for i, line in enumerate(lines) if _FIGURE_CAPTION.match(line)]
    used: set[int] = set()
    result: List[str] = []
    for index in range(figure_count):
        if index >= len(images):
            result.append('')
            continue
        position = images[index]
        candidates = sorted(
            (abs(c - position), c) for c in captions
            if c not in used and abs(c - position) <= 12
        )
        if not candidates:
            result.append('')
            continue
        _distance, line_no = candidates[0]
        used.add(line_no)
        result.append(lines[line_no].strip())
    return result


def collect_artifacts(
    document: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    article_md: str = '',
    paths: Optional[List[str]] = None,
    roles: Optional[List[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Tables and figures with recovered captions and owning section."""
    paths = paths or section_paths(chunks)
    roles = roles or section_roles(chunks)
    owner: Dict[str, int] = {}
    for index, chunk in enumerate(chunks):
        for ref in list(chunk.get('tables', [])) + list(chunk.get('figures', [])):
            owner.setdefault(ref, index)

    def section_of(item_id: str) -> tuple[str, str]:
        idx = owner.get(item_id)
        if idx is None:
            return '', ROLE_BODY
        return paths[idx], roles[idx]

    tables: List[Dict[str, Any]] = []
    for table in document.get('tables', []):
        caption = table_caption(table)
        match = _TABLE_CAPTION.match(caption)
        section, role = section_of(table.get('id', ''))
        tables.append({
            'id': table.get('id'),
            'number': _caption_number(match) if match else None,
            'caption': caption,
            'markdown': table_body(table),
            'path': table.get('path'),
            'pages': table.get('pages', []),
            'section': section,
            'role': role,
        })

    figures_in = document.get('figures', [])
    recovered = figure_captions_from_markdown(article_md, len(figures_in)) if article_md else []
    figures: List[Dict[str, Any]] = []
    for index, figure in enumerate(figures_in):
        caption = ' '.join(c for c in figure.get('captions') or [] if c).strip()
        if not caption and index < len(recovered):
            caption = recovered[index]
        match = _FIGURE_CAPTION.match(caption)
        section, role = section_of(figure.get('id', ''))
        figures.append({
            'id': figure.get('id'),
            'number': _caption_number(match) if match else None,
            'caption': caption,
            'description': figure.get('description', ''),
            'path': figure.get('path'),
            'pages': figure.get('pages', []),
            'section': section,
            'role': role,
        })
    return {'tables': tables, 'figures': figures}


def structure_signature(chunks: List[Dict[str, Any]]) -> str:
    """Hash of section paths/roles: changes when the structure heuristics do."""
    basis = '\n'.join(f"{c.get('path')}|{c.get('role')}" for c in chunks)
    return hashlib.sha256(basis.encode('utf-8')).hexdigest()[:16]


def strip_inline_images(document: Dict[str, Any]) -> bool:
    """Drop base64 ``image_uri`` blobs (the PNG is already on disk)."""
    changed = False
    for figure in document.get('figures', []):
        metadata = figure.get('image_metadata')
        if isinstance(metadata, dict) and 'image_uri' in metadata:
            metadata.pop('image_uri', None)
            changed = True
    return changed


def iter_body_chunks(
    chunks: Iterable[Dict[str, Any]], roles: List[str]
) -> Iterable[tuple[int, Dict[str, Any]]]:
    for index, (chunk, role) in enumerate(zip(chunks, roles)):
        if role not in EXCLUDED_ROLES:
            yield index, chunk


# ----------------------------------------------------------------------
# Metadata resolution: heuristics < LLM summary < manual overrides
# ----------------------------------------------------------------------

METADATA_OVERRIDES_PATH = Path(__file__).resolve().parents[1] / 'static' / 'json' / 'paper_metadata.json'


def load_metadata_overrides(path: str | Path = METADATA_OVERRIDES_PATH) -> Dict[str, Dict[str, Any]]:
    """Optional hand-curated ``{doc_id: {title, authors, year, venue, doi}}``."""
    path = Path(path)
    if not path.exists():
        return {}
    import json
    return json.loads(path.read_text(encoding='utf-8'))


def metadata_from_summary(structured: Dict[str, Any]) -> Dict[str, Any]:
    """Bibliographic fields extracted by a structured summary, if any."""
    if not structured:
        return {}
    biblio = structured.get('bibliographic') or structured
    year = biblio.get('year') or biblio.get('venue_year')
    year_match = _YEAR.search(str(year or ''))
    authors = biblio.get('authors') or []
    if isinstance(authors, str):
        authors = [a.strip() for a in authors.split(',') if a.strip()]
    return {
        'title': biblio.get('title') or '',
        'authors': authors,
        'year': int(year_match.group(1)) if year_match else None,
        'venue': biblio.get('venue') or '',
        'doi': biblio.get('doi') or None,
    }


def merge_metadata(base: Dict[str, Any], *updates: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Later updates win, but only with non-empty values."""
    merged = dict(base)
    for update in updates:
        for key, value in (update or {}).items():
            if value not in (None, '', [], {}):
                merged[key] = value
    return merged
