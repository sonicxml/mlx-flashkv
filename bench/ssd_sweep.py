"""Cold raw-read sweep over every tensor in a saved v1 snapshot."""

import json
import struct
import time

from bench.io_utils import _set_nocache
from inkling_kv.slab_io import ReadConfig, read_slab, reader_pool


def sweep(path, repeats=2):
    records = []
    with open(path, "rb", buffering=0) as f:
        _set_nocache(f.fileno())
        f.seek(8)
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        payload_bytes = sum(item["byte_length"] for item in header["tensors"])
        for threads in (1, 2, 4, 8):
            for chunk_mib in (1, 4, 8, 16):
                config = ReadConfig(threads, chunk_mib * 1024**2)
                seconds = []
                for _ in range(repeats):
                    with reader_pool(config) as pool:
                        start = time.perf_counter()
                        for item in header["tensors"]:
                            storage, _ = read_slab(
                                f.fileno(), item["byte_offset"], item["byte_length"], config, pool
                            )
                            storage.close()
                        seconds.append(time.perf_counter() - start)
                records.append(
                    {
                        "threads": threads,
                        "chunk_mib": chunk_mib,
                        "seconds": seconds,
                        "payload_bytes": payload_bytes,
                        "gbps": [payload_bytes / value / 1e9 for value in seconds],
                    }
                )
    return records
