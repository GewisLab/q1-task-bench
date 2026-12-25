import ast
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "upstream/primebot_rl_mjlab"
MANIFEST = json.loads((BUNDLE / "MANIFEST.json").read_text())
EXPECTED_PATHS = {row["path"] for row in MANIFEST["files"]}
FORBIDDEN_IMPORT_ROOTS = {"torch_npu", "triton", "cann", "hccl", "torchair", "q1_ascend"}


def _bundle_source_files():
    return {
        path.relative_to(BUNDLE).as_posix()
        for directory in (BUNDLE / "src", BUNDLE / "tests")
        for path in directory.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


def _git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def test_upstream_bundle_has_exact_file_set():
    assert _bundle_source_files() == EXPECTED_PATHS


def test_upstream_bundle_matches_manifest_hashes():
    for row in MANIFEST["files"]:
        data = (BUNDLE / row["path"]).read_bytes()
        assert len(data) == row["bytes"]
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        assert _git_blob_sha(data) == row["git_blob_sha"]


def test_upstream_bundle_has_no_vendor_sdk_imports():
    for row in MANIFEST["files"]:
        if not row["path"].endswith(".py"):
            continue
        tree = ast.parse((BUNDLE / row["path"]).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots = {node.module.split(".")[0]}
            else:
                continue
            assert not roots & FORBIDDEN_IMPORT_ROOTS, (row["path"], roots)
