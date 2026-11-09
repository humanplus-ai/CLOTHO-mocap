"""LIP with the original 341-byte serial protocol and latest-frame sampling."""

from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    entry = Path(__file__).resolve().with_name("online_fgp+LIP.py")
    sys.argv = [str(entry), "--input", "serial", "--protocol", "legacy341",
                "--sampling", "latest", *sys.argv[1:]]
    runpy.run_path(str(entry), run_name="__main__")
