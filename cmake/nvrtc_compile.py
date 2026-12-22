"""Compiles a CUDA source with NVRTC, to OptiX-IR or to PTX.

NVRTC and not nvcc because of --device-as-default-execution-space: the kernels and the vendored
sources they include have no __device__ on their functions (src/kernel/compat/cuda.h).

  nvrtc_compile.py <nvrtc library> <source> <output> [--depfile <file>] [options for NVRTC...]

The output is OptiX-IR when the options have --optix-ir, else PTX.
"""
import ctypes
import os
import re
import sys


def fail(message):
    sys.stderr.write(message.rstrip() + "\n")
    sys.exit(1)


def included(source, directories, seen):
    """The files a source includes with quotes or angle brackets, found in the directories."""
    try:
        with open(source, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return
    for name in re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', text, re.M):
        for directory in [os.path.dirname(source)] + directories:
            path = os.path.normpath(os.path.join(directory, name))
            if os.path.isfile(path):
                if path not in seen:
                    seen.add(path)
                    included(path, directories, seen)
                break


def main():
    if len(sys.argv) < 4:
        fail(__doc__)
    library, source, output = sys.argv[1:4]
    options = sys.argv[4:]
    depfile = None
    if "--depfile" in options:
        at = options.index("--depfile")
        depfile = options[at + 1]
        del options[at : at + 2]

    folder = os.path.dirname(os.path.abspath(library))
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(folder)
        # NVRTC loads its builtins library by name, which Windows looks for on PATH, not beside
        # NVRTC: where the toolkit is not on PATH (a CI runner's CUDA archives), it is not found
        # ("failed to open nvrtc-builtins64_128.dll"). Loaded first from NVRTC's folder, it is.
        for name in sorted(os.listdir(folder)):
            if name.startswith("nvrtc-builtins64_") and name.endswith(".dll"):
                ctypes.CDLL(os.path.join(folder, name))
    else:
        for name in sorted(os.listdir(folder)):
            if name.startswith("libnvrtc-builtins.so."):
                ctypes.CDLL(os.path.join(folder, name))
    nvrtc = ctypes.CDLL(library)
    nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p

    with open(source, "rb") as f:
        text = f.read()
    program = ctypes.c_void_p()
    result = nvrtc.nvrtcCreateProgram(ctypes.byref(program), text, source.encode(), 0, None, None)
    if result != 0:
        fail("nvrtcCreateProgram: " + nvrtc.nvrtcGetErrorString(result).decode())

    encoded = [o.encode() for o in options]
    result = nvrtc.nvrtcCompileProgram(program, len(encoded), (ctypes.c_char_p * len(encoded))(*encoded))
    size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetProgramLog(program, log)
    log = log.value.decode(errors="replace").strip()
    if result != 0:
        fail(log + "\n" + source + ": " + nvrtc.nvrtcGetErrorString(result).decode())
    if log:
        sys.stderr.write(log + "\n")

    get_size, get = (
        (nvrtc.nvrtcGetOptiXIRSize, nvrtc.nvrtcGetOptiXIR)
        if "--optix-ir" in options
        else (nvrtc.nvrtcGetPTXSize, nvrtc.nvrtcGetPTX)
    )
    if get_size(program, ctypes.byref(size)) != 0 or size.value == 0:
        fail(source + ": NVRTC made no output")
    code = ctypes.create_string_buffer(size.value)
    get(program, code)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "wb") as f:
        f.write(code.raw)

    if depfile:
        directories = [o[2:] for o in options if o.startswith("-I")]
        seen = set()
        included(source, directories, seen)
        with open(depfile, "w", encoding="utf-8") as f:
            escape = lambda p: p.replace("\\", "/").replace(" ", "\\ ")
            f.write(escape(output) + ": " + " ".join(escape(p) for p in sorted(seen)) + "\n")


if __name__ == "__main__":
    main()
