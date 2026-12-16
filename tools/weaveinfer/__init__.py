__all__ = ["llm"]

from importlib.metadata import version, PackageNotFoundError

for _pkg in ("weaveinfer", "weaveinfer-nightly", "weaveinfer-rocm"):
    try:
        __version__ = version(_pkg)
        break
    except PackageNotFoundError:
        continue
else:
    __version__ = "unknown"