"""Read and write paper notes in the paper repository (PAPERS_DIR).

Layout of the shared bib (one folder per paper, folder names may differ from
our doc_id):

    sharedBib/agentBound/AgentBound.pdf
    sharedBib/agentBound/AgentBound_narrative.md
    sharedBib/agentBound/img/image-1.png

Notes there are edited by hand (Obsidian-style Markdown), so writes are
guarded: a note is only overwritten when it has not changed since it was
loaded (mtime check) and files are replaced atomically. No backup copies are
written next to the notes: OneDrive keeps the version history.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import kb.config  # noqa: F401  (loads .env)

from .fileio import atomic_write_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUMMARY_KINDS = ('narrative', 'structured_full', 'technical', 'brief', 'bullet_points', 'layman')
_NOTE_NAME = re.compile(rf'^(?P<stem>.+)_(?P<kind>{"|".join(SUMMARY_KINDS)})\.md$')
_FIGURE_REF = re.compile(r'\]\((img/figure(\d+)\.png)\)')
IMAGE_TYPES = {'png', 'jpg', 'jpeg', 'gif', 'webp'}
MAX_IMAGE_BYTES = 10 * 1024 * 1024


class Conflict(Exception):
    """The note changed on disk since it was loaded."""

    def __init__(self, mtime: str, content: str):
        super().__init__('The note was modified elsewhere since it was opened.')
        self.mtime = mtime
        self.content = content


def shared_root(root: Optional[str | Path] = None) -> Optional[Path]:
    """The paper repository (PAPERS_DIR, formerly SHARED_BIB_DIR), or None
    when it is not configured / reachable."""
    from kb.config import papers_dir_setting

    value = root if root is not None else papers_dir_setting()
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_dir() else None


def safe_join(base: Path, relative: str) -> Path:
    """``base/relative`` that is guaranteed to stay inside ``base``."""
    relative = str(relative).replace('\\', '/')
    if not relative or relative.startswith('/') or re.match(r'^[A-Za-z]:', relative):
        raise ValueError('Absolute paths are not allowed.')
    base = base.resolve()
    target = (base / relative).resolve()
    if target != base and base not in target.parents:
        raise ValueError('Path escapes its folder.')
    return target


def _mtime(path: Path) -> str:
    # String: nanosecond timestamps exceed JavaScript's exact integer range.
    return str(path.stat().st_mtime_ns)


def find_folder(root: Path, doc_id: str, pdf_path: str = '') -> Optional[Path]:
    """The paper's folder: same name (case-insensitive), else a folder whose
    PDF has the doc_id / source PDF stem (e.g. agentBound/AgentBound.pdf)."""
    names = {doc_id.lower()}
    if pdf_path:
        names.add(Path(pdf_path).stem.lower())
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    for folder in folders:
        if folder.name.lower() in names:
            return folder
    for folder in folders:
        if any(pdf.stem.lower() in names for pdf in folder.glob('*.pdf')):
            return folder
    return None


def note_stem(folder: Path, doc_id: str) -> str:
    """File stem used for notes in this folder: existing notes win, then the PDF name."""
    for note in sorted(folder.glob('*.md')):
        match = _NOTE_NAME.match(note.name)
        if match:
            return match.group('stem')
    pdfs = sorted(folder.glob('*.pdf'))
    return pdfs[0].stem if pdfs else doc_id


def note_path(folder: Path, doc_id: str, kind: str) -> Path:
    if kind not in SUMMARY_KINDS:
        raise ValueError(f'Unknown summary kind: {kind}')
    return folder / f'{note_stem(folder, doc_id)}_{kind}.md'


def folder_index(root: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """(folder name -> folder, PDF stem -> folder), lower-cased, from one scan
    of the shared bib; ``find_folder`` per paper would rescan it every time."""
    by_name: Dict[str, Path] = {}
    by_pdf: Dict[str, Path] = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        by_name.setdefault(folder.name.lower(), folder)
        for pdf in folder.glob('*.pdf'):
            by_pdf.setdefault(pdf.stem.lower(), folder)
    return by_name, by_pdf


def notes_status(papers: List[Dict[str, Any]], root: Optional[Path]) -> Dict[str, Optional[str]]:
    """doc_id -> 'edited' (a note is in the shared bib), 'generated' (only
    generated summaries) or None. Papers need doc_id, pdf_path, document_path.
    Folders are matched like ``find_folder``: by name first, then PDF stem."""
    by_name, by_pdf = folder_index(root) if root else ({}, {})
    status: Dict[str, Optional[str]] = {}
    for paper in papers:
        names = [paper['doc_id'].lower()] + ([Path(paper['pdf_path']).stem.lower()] if paper.get('pdf_path') else [])
        folder = next((by_name[n] for n in names if n in by_name), None) or             next((by_pdf[n] for n in names if n in by_pdf), None)
        if shared_kinds(folder):
            status[paper['doc_id']] = 'edited'
        elif paper.get('document_path') and generated_kinds(paper['document_path']):
            status[paper['doc_id']] = 'generated'
        else:
            status[paper['doc_id']] = None
    return status


def shared_kinds(folder: Optional[Path]) -> List[str]:
    if folder is None:
        return []
    kinds = {m.group('kind') for m in (_NOTE_NAME.match(p.name) for p in folder.glob('*.md')) if m}
    return [k for k in SUMMARY_KINDS if k in kinds]


def ensure_folder(root: Path, doc_id: str, pdf_path: str = '') -> Path:
    """Find or create the paper's folder; copy the PDF in if none is there.
    Existing files are never overwritten."""
    folder = find_folder(root, doc_id, pdf_path) or (root / doc_id)
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(pdf_path) if pdf_path else None
    if source and source.is_file() and not any(folder.glob('*.pdf')):
        shutil.copy2(source, folder / source.name)
    return folder


# ----------------------------------------------------------------------
# Generated summaries (starting point for papers not yet in the shared bib)
# ----------------------------------------------------------------------


def generated_kinds(document_path: str | Path) -> List[str]:
    processed = Path(document_path).parent
    found = {p.stem for p in (processed / 'summaries').glob('*.json')}
    found |= {m.group('kind') for m in (_NOTE_NAME.match(p.name) for p in processed.glob('*.md')) if m}
    return [k for k in SUMMARY_KINDS if k in found]


def artifact_index(document: dict) -> Dict[str, Dict[str, Any]]:
    """Artifact id ("figure-4", "table-1") -> what is needed to embed it:
    kind, printed number ("3" for the paper's Figure 3), caption, and the
    figure file name or the table Markdown."""
    index: Dict[str, Dict[str, Any]] = {}
    for kind in ('figures', 'tables'):
        for artifact in (document.get('_artifacts') or {}).get(kind, []):
            number = artifact.get('number')
            index[artifact['id']] = {
                'kind': kind[:-1], 'number': None if number in (None, '', 'None') else str(number),
                'caption': ' '.join(str(artifact.get('caption') or '').split()),
                'file': Path(artifact.get('path') or '').name,
                'markdown': artifact.get('markdown') or '' if kind == 'tables' else '',
            }
    return index


_REF = r'`?\[(?:figure|table)-\d+\]`?'
_REF_GROUP = re.compile(rf'(?P<open>\(\s*)?(?P<refs>{_REF}(?:\s*(?:[–—-]|,|;|and|to|through)\s*{_REF})*)(?(open)\s*\))')
_REF_ID = re.compile(r'\[((figure|table)-(\d+))\]')
_LABEL_BEFORE = re.compile(r'(?:Fig(?:ure)?s?\.?|Tables?)\s*[A-Z]?\d+[a-z]?(?:\s*(?:[–—-]|,|and|to|through)\s*[A-Z]?\d+)*\s*$', re.I)


def _ref_ids(refs: str) -> List[str]:
    """Ids in a reference group, expanding ranges ([table-2]–[table-6])."""
    found = _REF_ID.findall(refs)
    ids: List[str] = []
    for i, (ref, kind, number) in enumerate(found):
        if i and re.search(rf'\[{found[i - 1][0]}\]`?\s*(?:[–—-]|to|through)\s*`?\[{ref}\]', refs) and kind == found[i - 1][1]:
            ids += [f'{kind}-{n}' for n in range(int(found[i - 1][2]) + 1, int(number))]
        ids.append(ref)
    return list(dict.fromkeys(ids))


def _artifact_label(ids: List[str], index: Dict[str, Dict[str, Any]]) -> str:
    known = [index[i] for i in ids if i in index]
    if not known:
        return ''
    kind = 'Figure' if known[0]['kind'] == 'figure' else 'Table'
    numbers = [a['number'] for a in known if a['number']]
    if not numbers:
        return kind.lower()
    if len(numbers) == 1:
        return f'{kind} {numbers[0]}'
    return f'{kind}s {numbers[0]}–{numbers[-1]}' if len(numbers) > 2 else f'{kind}s {numbers[0]} and {numbers[1]}'


def _artifact_block(artifact_id: str, artifact: Dict[str, Any], image_prefix: str) -> str:
    label = _artifact_label([artifact_id], {artifact_id: artifact})
    caption = artifact['caption'] or label.capitalize()
    if artifact['kind'] == 'figure':
        alt = caption.replace('[', '(').replace(']', ')')
        return f'![{alt}]({image_prefix}{artifact["file"]})'
    body = artifact['markdown'].strip()
    return f'**{caption}**\n\n{body}' if body else f'*{caption}*'


def embed_artifact_refs(markdown: str, index: Dict[str, Dict[str, Any]], image_prefix: str = 'img/') -> str:
    """Make ``[figure-4]`` / ``[table-1]`` references in a summary visible.

    Summaries cite artifacts by the ids the model was shown; nothing renders
    them (preview or Obsidian). Each reference becomes readable text ("as in
    Figure 3 (`[figure-4]`)" -> "as in Figure 3"; a bare "([table-1])" ->
    "(Table 1)"), and every referenced figure/table is embedded once, after
    the paragraph that first cites it. Unknown ids are left untouched; fenced
    code is never changed. Mirrored by embedArtifactRefs in reader.js."""
    if not index or not _REF_ID.search(markdown):
        return markdown
    embedded: set = set()
    blocks = re.split(r'(\n\s*\n)', markdown)
    fenced = False
    out: List[str] = []
    for block in blocks:
        fences = len(re.findall(r'^\s*(?:```|~~~)', block, re.M))
        if fenced or fences:
            out.append(block)
            fenced ^= fences % 2 == 1  # a block that opens (or closes) a code fence
            continue
        if not block.strip():
            out.append(block)
            continue
        pending: List[str] = []

        def replace(match: re.Match) -> str:
            ids = _ref_ids(match.group('refs'))
            if not any(i in index for i in ids):
                return match.group(0)
            pending.extend(i for i in ids if i in index and i not in embedded and i not in pending)
            before = match.string[max(0, match.start() - 40):match.start()]
            if _LABEL_BEFORE.search(before):
                return ''
            label = _artifact_label(ids, index)
            return f' ({label})' if match.group('open') else label

        text = _REF_GROUP.sub(replace, block)
        text = re.sub(r'[ \t]+([.,;:)])', r'\1', text)  # "Figure 3 ." left by a removed id
        text = re.sub(r'(?<=\S) {2,}(?=\S)', ' ', text)
        out.append(text)
        for artifact_id in pending:
            embedded.add(artifact_id)
            out.append('\n\n' + _artifact_block(artifact_id, index[artifact_id], image_prefix))
    return ''.join(out)


def generated_markdown(document_path: str | Path, kind: str, version: str = '') -> str:
    """The generated summary as Markdown, with figure links rewritten to
    ``img/figureN.png`` (copied into the shared folder on first save) and
    ``[figure-N]`` / ``[table-N]`` references embedded. ``version`` picks an
    earlier generation from ``summaries/history`` ('' when it does not exist)."""
    from .embedding_stage import load_document

    processed = Path(document_path).parent
    document = load_document(str(document_path))
    if version:
        from .summarization import load_summary_version, render_markdown

        result = load_summary_version(processed, kind, version)
        markdown = render_markdown(result, document, processed) if result else ''
    elif (processed / 'summaries' / f'{kind}.json').exists():
        from .summarization import load_summary_json, render_markdown

        result = load_summary_json(document, kind)
        markdown = render_markdown(result, document, processed) if result else ''
    else:
        exported = sorted(p for p in processed.glob(f'*_{kind}.md'))
        markdown = exported[0].read_text(encoding='utf-8') if exported else ''
    markdown = re.sub(r'\]\((?:\.\./)?extracted/figures/(figure\d+\.png)\)', r'](img/\1)', markdown)
    return embed_artifact_refs(markdown, artifact_index(document))


# ----------------------------------------------------------------------
# Notes
# ----------------------------------------------------------------------


def read_note(paper: Dict[str, Any], kind: str, root: Optional[Path]) -> Dict[str, Any]:
    """Shared note if it exists, else the generated summary, else empty."""
    folder = find_folder(root, paper['doc_id'], paper.get('pdf_path', '')) if root else None
    kinds = sorted(set(shared_kinds(folder)) | set(generated_kinds(paper['document_path'])),
                   key=SUMMARY_KINDS.index) or ['narrative']
    base = {'kind': kind, 'kinds': kinds, 'writable': root is not None,
            'folder': str(folder) if folder else None, 'in_shared_bib': folder is not None}
    if folder is not None:
        path = note_path(folder, paper['doc_id'], kind)
        if path.exists():
            return {**base, 'source': 'shared', 'content': path.read_text(encoding='utf-8'),
                    'mtime': _mtime(path), 'path': str(path)}
    content = generated_markdown(paper['document_path'], kind)
    return {**base, 'source': 'generated' if content else 'empty', 'content': content, 'mtime': None, 'path': None}


def _copy_referenced_figures(folder: Path, content: str, document_path: str | Path) -> None:
    figures = Path(document_path).parent.parent / 'extracted' / 'figures'
    for relative, number in _FIGURE_REF.findall(content):
        target = folder / relative
        source = figures / f'figure{number}.png'
        if not target.exists() and source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def write_note(paper: Dict[str, Any], kind: str, content: str, base_mtime: Optional[str],
               root: Optional[Path], force: bool = False) -> Dict[str, Any]:
    """Save a note into the shared bib.

    ``base_mtime`` is the mtime the editor loaded (None for a note that did
    not exist yet). If the file changed since, Conflict is raised unless
    ``force``.
    """
    if root is None:
        raise PermissionError('The paper repository (PAPERS_DIR) is not configured or not reachable.')
    folder = ensure_folder(root, paper['doc_id'], paper.get('pdf_path', ''))
    path = note_path(folder, paper['doc_id'], kind)
    if path.exists():
        current = _mtime(path)
        if not force and current != (base_mtime or ''):
            raise Conflict(current, path.read_text(encoding='utf-8'))
    elif base_mtime and not force:
        raise Conflict('', '')  # it existed when loaded and was deleted since
    _copy_referenced_figures(folder, content, paper['document_path'])
    atomic_write_text(path, content, newline='\n')  # retries while OneDrive holds the file
    return {'mtime': _mtime(path), 'path': str(path), 'folder': str(folder)}


def save_image(paper: Dict[str, Any], data: bytes, extension: str, root: Optional[Path]) -> str:
    """Store a pasted image as img/image.png, img/image-1.png, ... (the
    existing convention) and return its path relative to the paper folder."""
    if root is None:
        raise PermissionError('The paper repository (PAPERS_DIR) is not configured or not reachable.')
    extension = extension.lower().lstrip('.')
    if extension not in IMAGE_TYPES:
        raise ValueError(f'Unsupported image type: {extension}')
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError('Image larger than 10 MB.')
    folder = ensure_folder(root, paper['doc_id'], paper.get('pdf_path', ''))
    images = folder / 'img'
    images.mkdir(exist_ok=True)
    name = f'image.{extension}'
    index = 0
    while (images / name).exists():
        index += 1
        name = f'image-{index}.{extension}'
    (images / name).write_bytes(data)
    return f'img/{name}'


def shared_file(paper: Dict[str, Any], relative: str, root: Optional[Path]) -> Optional[Path]:
    """A file referenced by a note (e.g. ``img/image-1.png``). Figures not yet
    copied (``img/figureN.png``) fall back to the paper's extracted figures."""
    folder = find_folder(root, paper['doc_id'], paper.get('pdf_path', '')) if root else None
    if folder is not None:
        target = safe_join(folder, relative)
        if target.is_file():
            return target
    match = re.fullmatch(r'img/(figure\d+\.png)', relative.replace('\\', '/'))
    if match:
        figure = Path(paper['document_path']).parent.parent / 'extracted' / 'figures' / match.group(1)
        if figure.is_file():
            return figure
    return None


# ----------------------------------------------------------------------
# Export of generated summaries into the paper repository
# ----------------------------------------------------------------------

EXPORT_MARKER = '.kb-export.json'


def export_enabled() -> bool:
    return os.getenv('PAPERS_EXPORT_SUMMARIES', 'true').strip().lower() in {'1', 'true', 'yes', 'on'}


def _export_state(folder: Path) -> Dict[str, Any]:
    import json

    try:
        data = json.loads((folder / EXPORT_MARKER).read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def export_summaries(paper: Dict[str, Any], kinds: List[str], root: Optional[Path]) -> Dict[str, str]:
    """Write the generated summaries into the paper's repository folder as
    ``<paper>_<kind>.md`` (creating the folder and copying the PDF when
    needed). A note is replaced only if it is the one this function wrote
    and nobody edited it since (its mtime is recorded in .kb-export.json);
    notes written or edited by hand are kept. Returns kind -> outcome."""
    import json

    if root is None:
        return {kind: 'no paper repository' for kind in kinds}
    outcome: Dict[str, str] = {}
    folder = ensure_folder(root, paper['doc_id'], paper.get('pdf_path', ''))
    state = _export_state(folder)
    for kind in kinds:
        if kind not in SUMMARY_KINDS:
            continue
        content = generated_markdown(paper['document_path'], kind)
        if not content.strip():
            outcome[kind] = 'no generated summary'
            continue
        path = note_path(folder, paper['doc_id'], kind)
        if path.exists() and state.get(kind, {}).get('mtime') != _mtime(path):
            outcome[kind] = 'kept your note'
            continue
        _copy_referenced_figures(folder, content, paper['document_path'])
        atomic_write_text(path, content if content.endswith('\n') else content + '\n', newline='\n')
        state[kind] = {'mtime': _mtime(path), 'file': path.name}
        outcome[kind] = 'written'
    if any(v == 'written' for v in outcome.values()):
        atomic_write_text(folder / EXPORT_MARKER, json.dumps(state, indent=2), newline='\n')
    return outcome
