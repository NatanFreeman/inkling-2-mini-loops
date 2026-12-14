# SPDX-License-Identifier: Apache-2.0
"""Each mutant of kv_scope retention must fail test_kv_scope_retention.py (the test's power).

    python3 tests/v1/core/kv_scope_retention_mutants.py
"""
import subprocess
import sys

MUTANTS = {
    "the window's block hashed with the next block's hash": (
        "make_block_hash_with_group_id(hashes[index], manager.kv_cache_group_id)",
        "make_block_hash_with_group_id(hashes[min(index + 1, len(hashes) - 1)], manager.kv_cache_group_id)",
    ),
    "the final window not aligned to the hybrid's 64 tokens": (
        "end = boundary // align * align // manager.block_size",
        "end = boundary // manager.block_size",
    ),
    "released windows not hashed": (
        "            if index in window and index not in own:\n                self._hash_block(",
        "            if False:\n                self._hash_block(",
    ),
    "a tail kept for an earlier boundary taken as final": (
        "final = not unconfirmed and boundary == num_tokens // align * align",
        "final = not unconfirmed and boundary > 0",
    ),
    "final window not hashed at finish": (
        "            if not unconfirmed:\n                self._hash_final_window(",
        "            if False:\n                self._hash_final_window(",
    ),
}
PATH = "vllm/v1/core/kv_scope_retention.py"
source = open(PATH).read()
survived = []
try:
    for name, (old, new) in MUTANTS.items():
        assert source.count(old) == 1, name
        open(PATH, "w").write(source.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            "tests/v1/core/test_kv_scope_retention.py"], capture_output=True, text=True)
        killed = r.returncode != 0
        print(f"{'killed  ' if killed else 'SURVIVED'} {name}: {r.stdout.strip().splitlines()[-1]}")
        if not killed:
            survived.append(name)
finally:
    open(PATH, "w").write(source)
print(f"{len(MUTANTS) - len(survived)}/{len(MUTANTS)} killed")
sys.exit(1 if survived else 0)
