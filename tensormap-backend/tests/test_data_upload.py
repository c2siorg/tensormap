import tracemalloc
from pathlib import Path

from fastapi import UploadFile

from app.routers.data_upload import _UploadFileWrapper


def test_upload_file_wrapper_save_streams_without_ram_spike(
    tmp_path: Path,
) -> None:
    file_size = 25 * 1024 * 1024  # 25 MB test payload
    src_path = tmp_path / "source.csv"
    dest_path = tmp_path / "saved.csv"

    # Write 25 MB to disk so input creation isn't counted in RAM
    chunk = b"a,b,c,d\n" * (128 * 1024)  # 1 MB chunk
    with open(src_path, "wb") as f:
        for _ in range(25):
            f.write(chunk)

    with open(src_path, "rb") as raw_file:
        # Simulate prior read (e.g., size validation) before save()
        raw_file.seek(4096)
        upload = UploadFile(filename="source.csv", file=raw_file)
        wrapper = _UploadFileWrapper(upload)

        tracemalloc.start()
        try:
            wrapper.save(str(dest_path))
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    assert dest_path.stat().st_size == file_size
    assert dest_path.read_bytes() == src_path.read_bytes()
    # Old read() spiked >= 25 MB; streaming stays ~1-2 MB
    assert peak_bytes < 5 * 1024 * 1024
