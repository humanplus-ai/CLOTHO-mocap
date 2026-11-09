"""147-byte garment decoding with the original latest-frame LIP flow."""

from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    entry = Path(__file__).resolve().with_name("online_fgp+LIP.py")
    sys.argv = [str(entry), "--input", "serial", "--protocol", "garment147",
                "--sampling", "latest", *sys.argv[1:]]
    runpy.run_path(str(entry), run_name="__main__")
