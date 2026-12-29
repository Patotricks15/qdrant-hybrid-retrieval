"""Download public BEIR files with mandatory SHA-256 verification."""
from __future__ import annotations

import hashlib
import urllib.request

from common import ARCHIVES, DATA


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, digest in ARCHIVES.items():
        target = DATA / f"{name}.zip"
        temporary = DATA / f"{name}.zip.part"
        if target.exists():
            with target.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"{target}: checksum mismatch")
            print(f"Verified {target}")
            continue
        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
        created = False
        try:
            with temporary.open("xb") as output:
                created = True
                with urllib.request.urlopen(url, timeout=120) as response:
                    while block := response.read(1024 * 1024):
                        output.write(block)
            with temporary.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"{target}: checksum mismatch")
            if target.exists():
                raise FileExistsError(target)
            temporary.rename(target)
            print(f"Downloaded {target}")
        finally:
            if created and temporary.exists():
                temporary.unlink()


if __name__ == "__main__":
    main()
