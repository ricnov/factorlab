# read version from installed package
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("factorlab")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"