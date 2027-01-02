"""Gets the recorded situations that evaluate.py starts from.

    python situations.py <folder>

Writes situations.npz there. They're the states and actions of the first 600 or so episodes of
LeWorldModel's Push-T dataset (https://huggingface.co/datasets/quentinll/lewm-pusht, MIT License),
which is a compressed file of 13 GB. Only its first 400 MB are downloaded; on the disk it takes
1.8 GB until it's done.
"""

import sys
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import zstandard

URL = "https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst"
DOWNLOAD = 400 << 20


def main():
    folder = Path(sys.argv[1])
    compressed, file = folder / "pusht.h5.zst", folder / "pusht.h5"
    request = urllib.request.Request(URL, headers={"Range": f"bytes=0-{DOWNLOAD - 1}"})
    with urllib.request.urlopen(request) as response, open(compressed, "wb") as out:
        while len(data := response.read(1 << 20)):
            out.write(data)
            if out.tell() >= DOWNLOAD:
                break
    with open(compressed, "rb") as source, open(file, "wb") as out:
        reader = zstandard.ZstdDecompressor(max_window_size=1 << 31).stream_reader(source)
        while len(data := reader.read(1 << 22)):
            out.write(data)
        have = out.tell()

    # HDF5 doesn't open a file that's shorter than its header says. Extended, it reads what's there.
    with open(file, "r+b") as out:
        out.seek(28)
        out.truncate(int.from_bytes(out.read(8), "little"))
    with h5py.File(file, "r") as data:
        columns = {name: data[key] for name, key in
                   {"state": "state", "action": "action", "step": "step_idx", "episode": "episode_idx"}.items()}
        rows = min(_complete_rows(column, have) for column in columns.values())
        columns = {name: column[:rows] for name, column in columns.items()}
    whole = columns["episode"] != columns["episode"][-1]  # the last one may be cut
    np.savez_compressed(folder / "situations.npz", **{name: column[whole] for name, column in columns.items()})
    compressed.unlink()
    file.unlink()
    print(f"{whole.sum()} steps of {len(np.unique(columns['episode'][whole]))} episodes")


def _complete_rows(column, have):
    """How many rows from the first one on are in the first `have` bytes."""
    rows = 0
    while rows < len(column):
        chunk = column.id.get_chunk_info_by_coord((rows,) + (0,) * (column.ndim - 1))
        if chunk.byte_offset is None or chunk.byte_offset + chunk.size > have:
            break
        rows += column.chunks[0]
    return min(rows, len(column))


if __name__ == "__main__":
    main()
