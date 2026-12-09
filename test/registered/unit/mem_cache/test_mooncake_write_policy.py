"""Exercise production CLI metadata and write methods without accelerator imports."""

import __future__
import argparse
import ast
import dataclasses
import importlib.util
import logging
import os
import sys
import unittest
import uuid
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated as A
from typing import Optional
from unittest.mock import Mock, patch

SRT = Path(__file__).resolve().parents[4] / "python/sglang/srt"
STORE_PATH = SRT / "mem_cache/storage/mooncake_store/mooncake_store.py"


def _source_class(path, name, members, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.bases = []
    cls.decorator_list = []
    cls.body = [
        n
        for n in cls.body
        if getattr(n, "name", getattr(getattr(n, "target", None), "id", None)) in members
    ]
    module = ast.Module(body=[cls], type_ignores=[])
    exec(
        compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag),
        namespace,
    )
    return namespace[name]


class MooncakeWritePolicyTest(unittest.TestCase):
    def setUp(self):
        namespace = {
            "uuid": uuid,
            "time": SimpleNamespace(sleep=Mock()),
            "logger": logging.getLogger(__name__),
            "DFS_BATCH_PUT_TIMEOUT": -1606,
            "Sequence": Sequence,
        }
        cls = _source_class(
            STORE_PATH,
            "MooncakeStore",
            {"_write_config", "warmup", "_put_batch_zero_copy_impl", "_uses_multi_buffer"},
            namespace,
        )
        self.client = Mock()
        self.store = cls()
        self.store.store = self.client
        self.store.local_rank = 0
        self.store.write_replica_config = {"replica_num": 0, "dfs_replica_num": 1}
        self.store._replicate_config_cls = SimpleNamespace
        self.store._can_use_group_semantics = lambda: True

    def test_policy_reaches_single_and_multi_buffer_put_with_group_ids(self):
        for ptrs, sizes, method in (
            ([100], [8], "batch_put_from"),
            ([[100, 200]], [[8, 16]], "batch_put_from_multi_buffers"),
        ):
            for groups in (None, ["page0"]):
                with self.subTest(method=method, groups=groups):
                    native = getattr(self.client, method)
                    native.return_value = [0]
                    self.assertEqual(
                        self.store._put_batch_zero_copy_impl(["key"], ptrs, sizes, groups),
                        [0],
                    )
                    config = native.call_args.args[3]
                    self.assertEqual((config.replica_num, config.dfs_replica_num), (0, 1))
                    if groups is not None:
                        self.assertEqual(config.group_ids, groups)

    def test_unspecified_policy_keeps_native_defaults(self):
        self.store.write_replica_config = {}
        self.client.batch_put_from.return_value = [0]
        self.store._put_batch_zero_copy_impl(["key"], [100], [8])
        self.client.batch_put_from.assert_called_once_with(["key"], [100], [8])

    def test_group_length_mismatch_fails_before_write(self):
        with self.assertRaisesRegex(ValueError, "length must match"):
            self.store._put_batch_zero_copy_impl(["key"], [100], [8], [])
        self.client.batch_put_from.assert_not_called()

    def test_warmup_uses_policy_and_waits_for_dfs_publication(self):
        self.client.put.return_value = 0
        self.client.is_exist.side_effect = [0, 0, 1]
        self.client.get.return_value = bytes(4096)
        self.store.warmup()
        config = self.client.put.call_args.args[2]
        self.assertEqual((config.replica_num, config.dfs_replica_num), (0, 1))
        self.assertEqual(self.client.is_exist.call_count, 3)

    def test_warmup_fails_for_unpublished_or_corrupt_objects(self):
        self.client.put.return_value = 0
        self.client.is_exist.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "did not become readable"):
            self.store.warmup()
        self.client.is_exist.return_value = 1
        self.client.get.return_value = b"corrupt"
        with self.assertRaisesRegex(RuntimeError, "incorrect data"):
            self.store.warmup()

    def test_local_buffer_budget_is_validated_at_setup(self):
        tree = ast.parse(STORE_PATH.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if getattr(n, "name", None) == "_local_buffer_size")
        namespace = {"os": os, "DEFAULT_LOCAL_BUFFER_SIZE": 16 * 1024 * 1024}
        exec(
            compile(ast.Module(body=[fn], type_ignores=[]), str(STORE_PATH), "exec"),
            namespace,
        )
        for value in ("0", "1073741824", "-1", "garbage"):
            with self.subTest(value=value), patch.dict(
                os.environ, {"SGLANG_MOONCAKE_LOCAL_BUFFER_SIZE": value}
            ):
                if value in ("-1", "garbage"):
                    with self.assertRaises(ValueError):
                        namespace["_local_buffer_size"]()
                else:
                    self.assertEqual(namespace["_local_buffer_size"](), int(value))

    def test_cli_metadata_accepts_config_and_requires_linker(self):
        spec = importlib.util.spec_from_file_location(
            "_linker_arg_utils", SRT / "arg_groups/arg_utils.py"
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module}):
            spec.loader.exec_module(module)
            namespace = {"A": A, "Optional": Optional, "NS": module.NS, "Arg": module.Arg}
            cls = _source_class(
                SRT / "server_args.py",
                "ServerArgs",
                {
                    "unified_cache_external_linker_config",
                    "enable_unified_cache_external_linker",
                    "enable_hierarchical_cache",
                    "hicache_storage_backend",
                    "_handle_hicache",
                },
                namespace,
            )
            # Resolve the selected production annotations for dataclass CLI generation.
            cls.__annotations__ = {
                name: eval(value, namespace) for name, value in cls.__annotations__.items()
            }
            cls = dataclasses.dataclass(cls)
            parser = argparse.ArgumentParser()
            module.add_cli_args_from_dataclass(parser, cls)
            config = '{"memory_replica_num":0,"dfs_replica_num":1,"extra_backend_tag":"qwen38-dfs-only"}'
            args = cls(
                **vars(
                    parser.parse_args(
                        [
                            "--enable-unified-cache-external-linker",
                            "--unified-cache-external-linker-config",
                            config,
                        ]
                    )
                )
            )
            self.assertEqual(args.unified_cache_external_linker_config, config)
            self.assertEqual(
                module.namespace_of(cls)["unified_cache_external_linker_config"], "memory"
            )
            args._handle_hicache()
            args.enable_unified_cache_external_linker = False
            with self.assertRaisesRegex(ValueError, "requires.*external-linker"):
                args._handle_hicache()


if __name__ == "__main__":
    unittest.main()
