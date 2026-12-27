# Local Python test record

These runs use the same locked dependency versions and a release build of the Python extension. The native extension has a different hash before and after the placement change. Its **after** build had the same SHA-256 under both Python installations on this host, `581dde64ef841c0b4b2f74f5c10b99e80edbf8d4da47601504892d33579ebb61`. Paths, interpreter, build toolchain of the interpreter and scheduling also vary. There is no diagnosis of the cause.

| Source | CPython | Full pytest run, 4 workers | Result |
| --- | --- | --- | --- |
| 9d22852 | Ubuntu 3.12.3 | Default scheduling | 2,015 passed, 24 skipped |
| ab8afdc | Ubuntu 3.12.3 | Default scheduling | 1 failed, 2,014 passed, 24 skipped |
| ab8afdc | Ubuntu 3.12.3 | Separate rebuild, default scheduling | 2 failed, 2,013 passed, 24 skipped |
| ab8afdc | Ubuntu 3.12.3 | Grouped by file | 2 worker failures, 2,015 passes reported, 24 skipped |
| ab8afdc | uv 3.12.16 | Separate rebuild, default scheduling | 2,015 passed, 24 skipped |

On the Ubuntu build (`3.12.3-1ubuntu0.19`), workers exited with SIGSEGV in the residency, prefix or cache tier tests. Python stacks showed `json.loads` in `disagg._wall`. The grouped run returned a nonzero exit despite reporting 2,015 passes. I also saw the crash with no workers running the two cache tier and prefix files together. A native stack for one serial failure showed the interpreter’s `_json` extension at the top. These observations do not establish whether the change contributed.

## Controls

- Separate three-test runs on both revisions with the Ubuntu build and on the patch with 3.12.16 passed. The two files together also passed on the baseline and on the patch under 3.12.16.
- In a separate four-run control with Ubuntu 3.12.3, all 26 tests in those two files passed each time. I used a fresh baseline archive, one source path, one virtual environment, `PYTHONHASHSEED=0`, `-n 0 -p no:cacheprovider` and a fresh process for each run. Only the release extension in that tree was swapped in order before, after, after, before. Both extension hashes were checked as loaded. This control had no call tracing.
- The [diagnostic](wall.py) runs 27 ordinary tests in one process per build on 3.12.16. It intercepts calls to `disagg._wall`, proxies the original `step` method, records hashes of the two argument strings and the returned JSON, and forwards the return value unchanged to the original decoder. The unmodified suite above runs without this diagnostic.
- Eight of those tests exercised the method. The per-test call counts, byte counts and three ordered SHA-256 digests agreed between builds across **256,707 calls** and **1,431,558,356 output bytes**. Each string is UTF-8 with an eight-byte little-endian length prefix for hashing. The two diagnostic files here each hashed to `ee244642747e8e9b8dc25f34221c2b1f6bcf71b0c846a638abaa453a821b9ded`. This checks what those executions exchanged. It does not explain the earlier failures or guarantee stability on either interpreter.

## Commands

The [main guide](README.md) builds both Python extensions in the mesh36 section. From the same shell, after that section, run the complete suite on the patch and the optional serial diagnostic on both. This uses the 3.12.16 environment for both diagnostic processes. The script puts the corresponding checkout first on the import path and checks the extension path. The files contain counts and digests only.

```bash
(
    cd "$work/after"
    PYTEST_XDIST_AUTO_NUM_WORKERS=4 uv run --no-sync pytest -q -n auto
)
for side in before after
do
    (
        cd "$work/$side"
        "$work/after/.venv/bin/python" -I -B "$here/wall.py" "$work/wall-$side.json"
    )
done
cmp "$work/wall-before.json" "$work/wall-after.json"
sha256sum "$work"/wall-*.json
```

The serial test selection without instrumentation is `uv run --no-sync pytest -q -n 0 tests/python/test_cache_tiers.py tests/python/test_prefix.py`. The grouped full run used `-n auto --dist loadfile` with four workers. No failure-specific retry plugin, expectation change or extra test skip was added to the passing gate.
