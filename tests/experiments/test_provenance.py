"""The source fingerprint every run stamps. `beans_git_sha` reads "<sha>-dirty" for any
uncommitted tree and so names no tree at all; these are the properties that make `source_hash` the
key it cannot be."""

import zipfile

from experiments.provenance import REPO, source_files, source_hash


def test_source_files_names_are_unique_and_tree_prefixed():
    # beans/pretrain.py and experiments/pretrain.py are different files; flattening each tree
    # separately mapped them onto one archive name, and the snapshot kept only the second
    names = [name for name, _ in source_files()]
    assert len(names) == len(set(names))
    assert {"beans/pretrain.py", "experiments/pretrain.py"} <= set(names)


def test_source_files_excludes_bytecode():
    # __pycache__ is bytecode of the files already listed, and its mtimes move the archive's hash
    # between runs of an identical tree
    assert not [name for name, _ in source_files() if "__pycache__" in name]


def test_source_files_are_readable_and_inside_the_repo():
    for name, path in source_files():
        assert path.is_file() and path.relative_to(REPO)
        assert name == str(path.relative_to(REPO))


def test_source_hash_is_stable_and_content_addressed(tmp_path):
    first = source_hash()
    assert len(first) == 10 and int(first, 16) >= 0
    # content-addressed: the same bytes under the same names hash the same, whatever the mtimes.
    # Rebuilt by hand rather than via source_hash(), which is @cache'd on purpose (it must name the
    # tree the process STARTED on, not the tree at npz-write time).
    import hashlib

    h = hashlib.sha256()
    for name, path in source_files():
        h.update(name.encode())
        h.update(path.read_bytes())
    assert h.hexdigest()[:10] == first


def test_archive_and_hash_describe_the_same_file_list(tmp_path):
    # the point of sharing source_files(): a run's source.zip and its npz `beans_source_hash` are
    # the same statement, so neither can drift into describing a tree the other does not
    zip_path = tmp_path / "source.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for name, path in source_files():
            zipf.write(path, name)
    with zipfile.ZipFile(zip_path) as zipf:
        assert zipf.namelist() == [name for name, _ in source_files()]
