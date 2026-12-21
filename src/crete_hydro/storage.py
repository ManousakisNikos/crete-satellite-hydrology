import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile


def replace_with_retry(source, target):
    delays = (0.25, 0.5, 1, 2, 4)

    for delay in delays:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            print(f"CSV locked: {target.name}. Retry in {delay}s", flush=True)
            time.sleep(delay)

    os.replace(source, target)


def atomic_write_csv(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False
        ) as file:
            temporary = Path(file.name)
            data.to_csv(file, index=False)
            file.flush()
            os.fsync(file.fileno())

        replace_with_retry(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
