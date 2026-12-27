"""Says how the compiled OptiX kernel is built: its functions, the calls between them and their stack.

Usage: python3 tools/bench/kernel_check.py KERNELS.ptx [--max-calls N] [--max-frame BYTES] [--all]

A fast kernel is one piece: what a sample runs is inlined into the ray generation program, and
little lives on the stack (docs/PERFORMANCE_PLAN.md, phase 1). This reads the PTX of a build
(BUILD_DIR/plugin/usd/hdUcr/resources/ucr_kernels.ptx) and prints

  functions   those that are not entry points, each a call somebody pays for
  calls       call instructions to those functions (calls of OptiX's own are counted apart)
  frame       the largest local memory of one function or entry point, in bytes

and the functions with the largest frames; --all prints every one. With --max-calls or
--max-frame it exits with 1 when the kernel has more.
"""

import re
import sys

HEADER = re.compile(r"^(?:\.(?:visible|weak)\s+)?\.(func|entry)\s+(?:\(.*?\)\s*)?([A-Za-z_$][\w$]*)")
DEPOT = re.compile(r"__local_depot\d+\[(\d+)\]")
CALL = re.compile(r"^\s*call(?:\.uni)?\b(.*)")
NAME = re.compile(r"([A-Za-z_$][\w$]*)\s*,")


def plain(name):
    """ucr_path_trace of _Z14ucr_path_traceI...: enough of a mangled name to know it by."""
    found = re.match(r"_Z(\d+)", name)
    if not found:
        return name
    start = found.end()
    return name[start:start + int(found.group(1))]


def read(path):
    """The functions the file defines: {name: {entry, frame, calls: [callee, ...], lines}}."""
    with open(path, encoding="utf-8", errors="replace") as source:
        lines = source.read().split("\n")
    functions = {}
    i = 0
    while i < len(lines):
        header = HEADER.match(lines[i])
        if not header:
            i += 1
            continue
        # A declaration ends with ";", a definition goes on with "{".
        j = i
        while j < len(lines) and not lines[j].startswith("{") and not lines[j].rstrip().endswith(";"):
            j += 1
        if j >= len(lines) or not lines[j].startswith("{"):
            i = j + 1
            continue
        function = {"entry": header.group(1) == "entry", "frame": 0, "calls": [], "lines": 0}
        k = j + 1
        while k < len(lines) and not lines[k].startswith("}"):
            depot = DEPOT.search(lines[k])
            if depot:
                function["frame"] = max(function["frame"], int(depot.group(1)))
            call = CALL.match(lines[k])
            if call:
                # "call (retval0), name, (" on one line, or the name on the next.
                rest = re.sub(r"^\s*\(.*?\)\s*,", "", call.group(1))
                name = NAME.search(rest) or NAME.search(lines[k + 1] if k + 1 < len(lines) else "")
                function["calls"].append(name.group(1) if name else "?")
            k += 1
        function["lines"] = k - j
        functions[header.group(2)] = function
        i = k + 1
    return functions


def summary(path):
    functions = read(path)
    calls = [callee for function in functions.values() for callee in function["calls"]]
    return {
        "functions": sum(1 for function in functions.values() if not function["entry"]),
        "entries": sum(1 for function in functions.values() if function["entry"]),
        "calls": sum(1 for callee in calls if callee in functions),
        "intrinsic_calls": sum(1 for callee in calls if callee not in functions),
        "largest_frame": max((function["frame"] for function in functions.values()), default=0),
    }


def main():
    args = sys.argv[1:]
    limits = {}
    for option in ("--max-calls", "--max-frame"):
        if option in args:
            at = args.index(option)
            limits[option] = int(args[at + 1])
            del args[at:at + 2]
    everything = "--all" in args
    args = [a for a in args if a != "--all"]
    if len(args) != 1:
        print(__doc__)
        return 2
    functions = read(args[0])
    total = summary(args[0])
    print(f"{total['functions']} functions, {total['entries']} entry points, {total['calls']} calls between them "
          f"({total['intrinsic_calls']} of OptiX's own), largest frame {total['largest_frame']} bytes")
    callers = {}
    for function in functions.values():
        for callee in function["calls"]:
            callers[callee] = callers.get(callee, 0) + 1
    rows = sorted(functions.items(), key=lambda item: -item[1]["frame"])
    print(f"{'frame':>7} {'lines':>7} {'called':>7}  name")
    for name, function in rows if everything else rows[:8]:
        kind = " (entry)" if function["entry"] else ""
        print(f"{function['frame']:>7} {function['lines']:>7} {callers.get(name, 0):>7}  {plain(name)}{kind}")
    failed = False
    if "--max-calls" in limits and total["calls"] > limits["--max-calls"]:
        print(f"more than {limits['--max-calls']} calls")
        failed = True
    if "--max-frame" in limits and total["largest_frame"] > limits["--max-frame"]:
        print(f"a frame of more than {limits['--max-frame']} bytes")
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
