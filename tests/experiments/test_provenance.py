"""The source fingerprint every run stamps, which is what names the tree when the git sha cannot."""

from experiments.provenance import source_files


def test_source_files_names_are_unique_and_tree_prefixed():
    """Archive names keep their tree prefix, so beans/pretrain.py and experiments/pretrain.py stay
    two entries instead of collapsing onto one."""
    names = [name for name, _ in source_files()]
    assert len(names) == len(set(names))
    assert {"beans/pretrain.py", "experiments/pretrain.py"} <= set(names)


def test_source_files_excludes_bytecode():
    """__pycache__ is bytecode of the files already listed, and its mtimes would move the hash
    between runs of an identical tree."""
    assert not [name for name, _ in source_files() if "__pycache__" in name]
