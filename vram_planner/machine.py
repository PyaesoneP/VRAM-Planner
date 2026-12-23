"""What a measured row was measured ON.

A row used to record its GPU's name and nothing else about the machine, with the
llama.cpp build only in the file name. The store outlives driver updates,
rebuilds and whole computers, so two rows that look comparable may not be: a
regression caused by a rebuild reads exactly like noise.
"""
import hashlib, os, platform, re, subprocess
from .const import __version__
from .gpu import gpu_list

FIELDS = ("gpu", "vram_mib", "os", "arch", "llama_cpp_version", "binary_sha256",
          "planner_version")

# planner_version is recorded but is not identity: a planner release does not
# change how fast llama.cpp runs, and splitting on it would orphan every
# campaign at each upgrade.
_IDENTITY = tuple(f for f in FIELDS if f != "planner_version")

_BINARY_CACHE = {}


def _binary_facts(exe):
    """(version line, sha256) of a llama-server binary; None for what is unknown.

    Cached on path, size and mtime: a campaign asks once per row, and hashing
    and launching the binary each time would sit between measurements."""
    try:
        st = os.stat(exe)
    except (OSError, TypeError):
        return None, None
    key = (os.path.abspath(exe), st.st_size, st.st_mtime_ns)
    if key in _BINARY_CACHE:
        return _BINARY_CACHE[key]
    sha = None
    try:
        h = hashlib.sha256()
        with open(exe, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
    except OSError:
        pass
    version = None
    try:
        p = subprocess.run([exe, "--version"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=15,
                           cwd=os.path.dirname(os.path.abspath(exe)))
        m = re.search(r"^version:\s*(.+?)\s*$",
                      p.stdout.decode("utf-8", "replace"), re.M)
        version = m.group(1) if m else None
    except (OSError, subprocess.SubprocessError):
        pass
    _BINARY_CACHE[key] = (version, sha)
    return version, sha


def fingerprint(exe=None):
    """The machine block stamped on every new row."""
    gpus = gpu_list()
    version, sha = _binary_facts(exe)
    return {"gpu": gpus[0]["name"] if gpus else None,
            "vram_mib": gpus[0]["total_mib"] if gpus else None,
            "os": platform.system() or None, "arch": platform.machine() or None,
            "llama_cpp_version": version, "binary_sha256": sha,
            "planner_version": __version__}


def machine_key(row):
    """Identity for grouping. None for a row recorded before fingerprints, which
    is its own group: unknown is not equal to any known machine."""
    m = row.get("machine")
    return tuple(m.get(f) for f in _IDENTITY) if isinstance(m, dict) else None


def machine_id(row):
    """Short stable name for machine_key(), "" for an unrecorded machine."""
    key = machine_key(row)
    return "" if key is None else hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:12]


def describe(row):
    m = row.get("machine")
    if not isinstance(m, dict):
        return "machine not recorded"
    return "%s, %s %s, llama.cpp %s" % (
        m.get("gpu") or "no GPU", m.get("os") or "?", m.get("arch") or "?",
        m.get("llama_cpp_version") or (m.get("binary_sha256") or "unknown")[:12])
