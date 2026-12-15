#!/usr/bin/env python3
"""Compatibility shim forwarding to canonical tools/arifi-converters/df11_ple_codec.py."""
import pathlib, runpy, sys

_TARGET = pathlib.Path(__file__).resolve().parent.parent / "tools" / "arifi-converters" / "df11_ple_codec.py"
if __name__ == "__main__":
    runpy.run_path(str(_TARGET), run_name="__main__")
