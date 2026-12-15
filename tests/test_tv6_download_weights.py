"""Offline tests for checkpoint selection, revision pinning and cache safety."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from huggingface_hub.hf_api import RepoFile

from scripts import download_weights as weights


def repo_file(path: str, size: int = 4) -> RepoFile:
    return RepoFile(path=path, size=size, oid="test", type="file")


class FakeApi:
    def __init__(self, files):
        self.files = files
        self.revisions = []

    def model_info(self, repo_id, *, revision, token):
        self.revisions.append(revision)
        return SimpleNamespace(sha=revision if revision != "main" else "a" * 40)

    def list_repo_tree(self, repo_id, *, revision, recursive, token):
        return self.files[revision]


class DownloadWeightsTest(unittest.TestCase):
    def setUp(self):
        self.manifest = weights.load_manifest()
        self.tv4_revision = self.manifest["artifacts"]["seqxgpt_lite"]["revision"]

    def test_mode_mapping_and_tv4_revision(self):
        self.assertEqual(self.manifest["modes"]["fast"], ["phobert_doc", "phobert_boundary"])
        self.assertEqual(self.manifest["modes"]["lite"], ["hybrid_lite", "seqxgpt_lite"])
        self.assertEqual(self.manifest["modes"]["full"], ["hybrid", "seqxgpt_phogpt"])
        self.assertEqual(self.manifest["artifacts"]["seqxgpt_phogpt"]["revision"], self.tv4_revision)
        self.assertEqual(self.tv4_revision, "15a841e0141134efb84090794f3d378b7d827b4e")
        self.assertEqual(self.manifest["artifacts"]["seqxgpt_lite"]["path"], "seqxgpt_lite_qwen05b/best_model.pt")
        self.assertEqual(self.manifest["artifacts"]["seqxgpt_phogpt"]["path"], "seqxgpt_phogpt4b/best_model.pt")
        self.assertEqual(self.manifest["artifacts"]["phobert_doc"]["path"], "phobert_doc/best_model.pt")
        self.assertEqual(self.manifest["artifacts"]["hybrid_lite"]["path"], "hybrid_lite_qwen05b/best_model.pt")
        self.assertEqual(self.manifest["artifacts"]["hybrid"]["path"], "hybrid_phogpt4b/best_model.pt")
        self.assertEqual(self.manifest["artifacts"]["phobert_boundary"]["path"], "phobert_boundary/best_model.pt")
        self.assertEqual(self.manifest["artifacts"]["phobert_boundary"]["revision"], "97bd0e77c80fb0295d40d097ca0a69f2d559365f")
        self.assertEqual(self.manifest["artifacts"]["phobert_boundary"]["sha256"], "0b98167bde41e5bc9ec309a76327d44d073d3cc1cb5653088d9e527a46d77031")

    def test_inventory_resolves_main_and_pinned_revision(self):
        api = FakeApi({
            "a" * 40: [repo_file("future/best_model.pt")],
            self.tv4_revision: [repo_file("seqxgpt_lite_qwen05b/best_model.pt")],
            "97bd0e77c80fb0295d40d097ca0a69f2d559365f": [repo_file("phobert_boundary/best_model.pt")],
        })
        found = weights.inspect_revisions(api, self.manifest, token=None)
        self.assertEqual(api.revisions, ["main", self.tv4_revision, "97bd0e77c80fb0295d40d097ca0a69f2d559365f"])
        self.assertIn("seqxgpt_lite_qwen05b/best_model.pt", found[self.tv4_revision][1])

    def test_missing_mapping_blocks_download(self):
        files = {"seqxgpt_lite_qwen05b/best_model.pt": repo_file("seqxgpt_lite_qwen05b/best_model.pt")}
        inventories = {self.tv4_revision: (self.tv4_revision, files), "main": ("a" * 40, {})}
        manifest = deepcopy(self.manifest)
        manifest["artifacts"]["hybrid_lite"]["path"] = None
        with tempfile.TemporaryDirectory() as temp, patch.object(weights, "snapshot_download") as download:
            with self.assertRaisesRegex(weights.DownloadError, "hybrid_lite"):
                weights.download_selected(manifest, manifest["modes"]["lite"], inventories, Path(temp), None)
            download.assert_not_called()

    def test_checkpoint_absent_on_hub_blocks_download(self):
        inventories = {self.tv4_revision: (self.tv4_revision, {})}
        with tempfile.TemporaryDirectory() as temp, patch.object(weights, "snapshot_download") as download:
            with self.assertRaisesRegex(weights.DownloadError, "chưa tồn tại"):
                weights.download_selected(self.manifest, ["seqxgpt_lite"], inventories, Path(temp), None)
            download.assert_not_called()

    def test_single_artifact_downloads_only_verified_files_and_reuses_cache(self):
        checkpoint = "seqxgpt_lite_qwen05b/best_model.pt"
        config = "seqxgpt_lite_qwen05b/config.json"
        unrelated = "seqxgpt_phogpt4b/best_model.pt"
        files = {path: repo_file(path) for path in (checkpoint, config, unrelated)}
        inventories = {self.tv4_revision: (self.tv4_revision, files)}
        calls = []
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp) / "snapshot"

            def fake_download(**kwargs):
                calls.append(kwargs)
                for path in kwargs["allow_patterns"]:
                    local = snapshot / path
                    local.parent.mkdir(parents=True, exist_ok=True)
                    if not local.exists():
                        local.write_bytes(b"data")
                return str(snapshot)

            with patch.object(weights, "snapshot_download", side_effect=fake_download):
                result = weights.download_selected(
                    self.manifest, ["seqxgpt_lite"], inventories, Path(temp) / "cache", None
                )
            self.assertEqual(result["seqxgpt_lite"].read_bytes(), b"data")
            self.assertEqual(calls[0]["revision"], self.tv4_revision)
            self.assertEqual(set(calls[0]["allow_patterns"]), {checkpoint, config})
            self.assertNotIn(unrelated, calls[0]["allow_patterns"])
            self.assertEqual(len(calls), 1)

    def test_token_precedence_and_no_unsafe_cache_path(self):
        with tempfile.TemporaryDirectory() as temp:
            env_file = Path(temp) / ".env"
            env_file.write_text("HF_TOKEN='from-file'\n", encoding="utf-8")
            with patch.dict("os.environ", {"HF_TOKEN": "from-env"}):
                self.assertEqual(weights.read_token(env_file), "from-env")
            with patch.dict("os.environ", {"HF_TOKEN": ""}):
                self.assertEqual(weights.read_token(env_file), "from-file")
        with self.assertRaisesRegex(weights.DownloadError, "ngoài Git"):
            weights._cache_dir(str(weights.ROOT / "untracked_cache"))

    def test_missing_hf_token_returns_none(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict("os.environ", {"HF_TOKEN": ""}):
                self.assertIsNone(weights.read_token(Path(temp) / "missing.env"))

    def test_boundary_digest_mismatch_blocks_result(self):
        key = "phobert_boundary"
        artifact = self.manifest["artifacts"][key]
        revision = artifact["revision"]
        checkpoint = artifact["path"]
        inventories = {revision: (revision, {checkpoint: repo_file(checkpoint)})}
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp) / "snapshot"

            def fake_download(**kwargs):
                local = snapshot / checkpoint
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(b"data")
                return str(snapshot)

            with patch.object(weights, "snapshot_download", side_effect=fake_download):
                with self.assertRaisesRegex(weights.DownloadError, "SHA-256"):
                    weights.download_selected(self.manifest, [key], inventories, Path(temp) / "cache", None)

    def test_public_backbones_do_not_send_org_scoped_token(self):
        calls = []

        def fake_download(**kwargs):
            calls.append(kwargs)
            if kwargs["token"] not in (False, None):
                raise AssertionError("Public backbone should not send restricted HF_TOKEN first")
            return "/tmp/phobert"

        with tempfile.TemporaryDirectory() as temp:
            env_file = Path(temp) / ".env"
            env_file.write_text("HF_TOKEN=hf_org_scoped_only\n", encoding="utf-8")
            with patch.dict("os.environ", {"HF_TOKEN": ""}), patch.object(
                weights, "snapshot_download", side_effect=fake_download
            ):
                rc = weights.download_backbones(
                    ("vinai/phobert-base-v2",), ("*.json",), cache_dir=Path(temp) / "hf", env_file=env_file
                )
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["token"], False)

    def test_gated_backbone_falls_back_to_configured_token(self):
        calls = []

        def fake_download(**kwargs):
            calls.append(kwargs["token"])
            if kwargs["token"] is False:
                resp = SimpleNamespace(status_code=401, headers={}, request=None)
                raise weights.HfHubHTTPError("401 Unauthorized", response=resp)
            return "/tmp/gated"

        with tempfile.TemporaryDirectory() as temp:
            env_file = Path(temp) / ".env"
            env_file.write_text("HF_TOKEN=hf_valid_token\n", encoding="utf-8")
            with patch.dict("os.environ", {"HF_TOKEN": ""}), patch.object(
                weights, "snapshot_download", side_effect=fake_download
            ):
                rc = weights.download_backbones(
                    ("org/gated-backbone",), ("*.json",), cache_dir=Path(temp) / "hf", env_file=env_file
                )
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [False, "hf_valid_token"])

    def test_gated_phobert_falls_back_to_embedded_boundary_checkpoint(self):
        def always_gated(**kwargs):
            resp = SimpleNamespace(status_code=403, headers={}, request=None)
            raise weights.GatedRepoError("403 Forbidden", response=resp)

        with tempfile.TemporaryDirectory() as temp:
            env_file = Path(temp) / ".env"
            env_file.write_text("HF_TOKEN=hf_org_scoped_only\n", encoding="utf-8")
            ckpt_cache = Path(temp) / "weights" / "hf"
            with patch.dict("os.environ", {"HF_TOKEN": ""}), patch.object(
                weights, "snapshot_download", side_effect=always_gated
            ), patch.object(weights, "main", return_value=0) as fallback_main:
                rc = weights.download_backbones(
                    ("vinai/phobert-base-v2",), ("*.json",),
                    cache_dir=ckpt_cache, checkpoint_cache=ckpt_cache, env_file=env_file,
                )
        self.assertEqual(rc, 0)
        fallback_main.assert_called_once_with([
            "--artifact", "phobert_boundary",
            "--cache-dir", str(ckpt_cache),
            "--env-file", str(env_file),
        ])


if __name__ == "__main__":
    unittest.main()
