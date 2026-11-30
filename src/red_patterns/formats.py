"""Physical-field HDF5 formats shared by generation and analysis."""

FORMAT_VERSION = 2


def require_version(handle):
    version = handle.attrs.get("format_version")
    if getattr(version, "ndim", 0) != 0 or version != FORMAT_VERSION:
        raise ValueError(
            f"{handle.filename}: unsupported or unversioned HDF5 format. "
            f"Regenerate with format version {FORMAT_VERSION}."
        )
