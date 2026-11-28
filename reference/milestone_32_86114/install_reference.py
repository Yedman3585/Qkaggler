"""Validate and materialize the public 32.86114 milestone reference.

The public dataset stores complete submissions as ``.pack`` ZIP archives.  This
script checks the dataset manifest, checks every selected circuit member, and
writes a Kaggle-ready ``submission.zip``. It extracts only the chemistry
factorisation needed as an optimisation seed by default; ``--extract-all`` also
extracts the large DQI circuit. It never overwrites output artifacts unless
``--force`` is provided.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
DEFAULT_DATA = PACKAGE / "data"
DEFAULT_WORK = HERE / "work"


def sha256_file(path: Path, chunk: int = 1 << 23) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_member(archive: zipfile.ZipFile, member: str, chunk: int = 1 << 23) -> str:
    digest = hashlib.sha256()
    with archive.open(member) as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, filename = line.split(maxsplit=1)
            result[filename.removeprefix("./")] = digest
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--label", choices=("final", "d"), default="final")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--extract-all", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data = args.data.resolve()
    work = args.work.resolve()
    manifest_path = data / "MANIFEST.sha256"
    if not manifest_path.is_file():
        sys.exit(f"missing manifest: {manifest_path}")
    manifest = read_manifest(manifest_path)

    for filename in ("submission_final.pack", "submission_d.pack", "LICENSE", "NOTICE"):
        path = data / filename
        expected = manifest.get(filename)
        if not path.is_file() or expected is None:
            sys.exit(f"missing carried artifact or its manifest entry: {filename}")
        actual = sha256_file(path)
        if actual != expected:
            sys.exit(f"SHA-256 mismatch for {filename}: {actual} != {expected}")

    prefix = f"{args.label}/"
    expected_members = {
        name.removeprefix(prefix): digest
        for name, digest in manifest.items()
        if name.startswith(prefix)
    }
    if not expected_members:
        sys.exit(f"manifest contains no members for label {args.label!r}")

    pack = data / f"submission_{args.label}.pack"
    with zipfile.ZipFile(pack) as source:
        members = [entry.filename for entry in source.infolist()]
        if members != list(expected_members):
            sys.exit("unexpected archive members or member order")
        for member, expected in expected_members.items():
            actual = sha256_member(source, member)
            if actual != expected:
                sys.exit(f"SHA-256 mismatch for archive member {member}")

        output = work / "submission.zip"
        extracted = work / args.label
        if (output.exists() or extracted.exists()) and not args.force:
            sys.exit(f"{work} already has materialized artifacts; use --force to replace them")
        if args.force:
            shutil.rmtree(extracted, ignore_errors=True)
            output.unlink(missing_ok=True)
        work.mkdir(parents=True, exist_ok=True)

        # A .pack is already a valid ZIP submission. Byte-copy it instead of
        # recompressing hundreds of MiB of DQI data, then confirm that copy.
        shutil.copyfile(pack, output)
        if sha256_file(output) != manifest[f"submission_{args.label}.pack"]:
            sys.exit("submission ZIP differs from its validated source pack")
        seed_member = "dfthcsos/submission.npz"
        extracted.mkdir(parents=True, exist_ok=True)
        # The chemistry family is compact and is needed for a direct official
        # verifier run. Do not extract the much larger DQI circuit unless the
        # caller explicitly asks for every circuit.
        for member in expected_members:
            if member.startswith("dfthcsos/"):
                source.extract(member, extracted)
        if args.extract_all:
            source.extractall(extracted)

    print(f"validated {len(expected_members)} {args.label!r} members")
    print(f"submission: {output}")
    print(f"chemistry:  {extracted / 'dfthcsos'}")
    if args.extract_all:
        print(f"extracted:  {extracted}")


if __name__ == "__main__":
    main()
