from pathlib import Path

def safe_read_text(file_path: str | Path, max_size_mb: int = 5) -> str:
    path = Path(file_path)

    try:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        if path.stat().st_size > max_size_mb * 1024 * 1024:
            raise ValueError(f"File too large: {path}")

        return path.read_text(encoding="utf-8")

    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="replace")