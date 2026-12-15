#!/usr/bin/env python3
"""Compatibility shim forwarding to canonical tools/arifi-converters/convert_solospec_lora_to_gguf.py."""
import pathlib, runpy, sys

_TARGET = pathlib.Path(__file__).resolve().parent.parent / "tools" / "arifi-converters" / "convert_solospec_lora_to_gguf.py"
if __name__ == "__main__":
    runpy.run_path(str(_TARGET), run_name="__main__")
