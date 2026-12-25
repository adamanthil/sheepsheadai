"""Writing a file so that it is never seen partial: a run reads a file's
existence as its step being done."""

import json
import os


def write_json_atomically(path: str, obj) -> None:
    """Write ``obj`` as indented JSON at ``path``, through a temporary file
    renamed into place."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)
