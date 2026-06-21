from pathlib import Path
from typing import Iterator
from loguru import logger


class DataLoader:
    """加载原始非结构化数据."""

    @staticmethod
    def load_text(path: Path | str) -> str:
        """加载单个文本文件."""
        path = Path(path)
        logger.info(f"Loading text from {path}")
        return path.read_text(encoding="utf-8")

    @staticmethod
    def load_directory(dir_path: Path | str, pattern: str = "*.txt") -> Iterator[tuple[str, str]]:
        """批量加载目录下匹配的文件，返回 (filename, content) 迭代器."""
        dir_path = Path(dir_path)
        logger.info(f"Loading files from {dir_path} with pattern '{pattern}'")
        for file_path in sorted(dir_path.glob(pattern)):
            yield file_path.name, file_path.read_text(encoding="utf-8")

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 200) -> list[str]:
        """将长文本切分为重叠的块，便于 LLM 处理."""
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap
        logger.info(f"Text chunked into {len(chunks)} pieces")
        return chunks
