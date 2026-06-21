import tempfile
from pathlib import Path
from src.data import DataLoader


def test_load_text():
    loader = DataLoader()
    
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("Hello World")
        temp_path = f.name
    
    try:
        text = loader.load_text(Path(temp_path))
        assert text == "Hello World"
    finally:
        import os
        os.unlink(temp_path)


def test_load_and_chunk_workflow():
    loader = DataLoader()
    
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("阿里巴巴由马云创立\n" * 100)
        temp_path = f.name
    
    try:
        text = loader.load_text(Path(temp_path))
        chunks = loader.chunk_text(text, chunk_size=50)
        assert len(chunks) > 0
        for chunk in chunks:
            assert "阿里巴巴" in chunk or "马云" in chunk
    finally:
        import os
        os.unlink(temp_path)


def test_chunk_text_with_overlap():
    loader = DataLoader()
    
    text = "A" * 1000
    chunks = loader.chunk_text(text, chunk_size=500, overlap=100)
    
    assert len(chunks) == 3
    assert len(chunks[0]) == 500
    assert len(chunks[1]) == 500
    assert len(chunks[2]) == 100


def test_chunk_text_empty():
    loader = DataLoader()
    
    chunks = loader.chunk_text("")
    assert len(chunks) == 0


def test_chunk_text_short():
    loader = DataLoader()
    
    chunks = loader.chunk_text("Short text")
    assert len(chunks) == 1
    assert chunks[0] == "Short text"
