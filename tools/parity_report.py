"""Renders the parity cases on every backend a build has and writes one page of what they look like.

Usage: python3 tools/parity_report.py BUILD_DIR [OUT_DIR] [--converged]

Runs the build's parity tests through ctest (which gives them the environment they need): Metal
and OptiX against the CPU where the build has them, and the CPU against the golden images in
tests/golden. Each writes its images, the difference from the reference and its checks to a folder
of OUT_DIR (default: BUILD_DIR/parity_report); OUT_DIR/index.html links them. --converged runs the
converged checks too, which take longer. Exits with 1 when a check failed.
"""

import html
import os
import re
import subprocess
import sys


def tests_of(build):
    listing = subprocess.run(["ctest", "--test-dir", build, "-N"], capture_output=True, text=True).stdout
    return set(re.findall(r"Test\s+#\d+: (\S+)", listing))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    build = os.path.abspath(args[0])
    out = os.path.abspath(args[1] if len(args) > 1 else os.path.join(build, "parity_report"))
    os.makedirs(out, exist_ok=True)
    have = tests_of(build)
    wanted = ["metal_parity_test", "optix_parity_test", "golden_test"]
    if "--converged" in sys.argv:
        wanted += ["metal_converged_test", "optix_converged_test"]
    rows = []
    failed = False
    for test in wanted:
        if test not in have:
            continue
        folder = os.path.join(out, test)
        os.makedirs(folder, exist_ok=True)
        env = dict(os.environ, UCR_PARITY_REPORT=folder)
        print(f"{test} ...", flush=True)
        run = subprocess.run(["ctest", "--test-dir", build, "-R", f"^{test}$", "-V"], env=env, capture_output=True,
                             text=True)
        lines = [re.sub(r"^\d+: ", "", l) for l in run.stdout.splitlines()]
        checks = [l for l in lines if l.startswith(("ok   ", "FAIL "))]
        fails = [l for l in checks if l.startswith("FAIL")]
        passed = run.returncode == 0
        failed = failed or not passed
        print(f"  {len(checks) - len(fails)} of {len(checks)} checks passed" + ("" if passed else ", FAILED"))
        for l in fails:
            print("  " + l)
        with open(os.path.join(folder, "log.txt"), "w", encoding="utf-8") as f:
            f.write(run.stdout)
        page = f"{test}/index.html" if os.path.exists(os.path.join(folder, "index.html")) else f"{test}/log.txt"
        rows.append((test, passed, len(checks), fails, page))

    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write('<!DOCTYPE html><html><head><meta charset="utf-8"><title>Parity</title><style>'
                "body{font:14px system-ui,sans-serif;margin:24px;color:#222}td,th{padding:4px 12px;text-align:left}"
                ".fail{color:#b00020;font-weight:600}</style></head><body><h1>Parity</h1><table>"
                "<tr><th>test</th><th>result</th><th>checks</th><th>failed</th></tr>\n")
        for test, passed, count, fails, page in rows:
            f.write(f'<tr><td><a href="{page}">{test}</a></td>'
                    f'<td class="{"" if passed else "fail"}">{"passed" if passed else "FAILED"}</td>'
                    f"<td>{count}</td><td>{'<br>'.join(html.escape(l) for l in fails)}</td></tr>\n")
        f.write("</table></body></html>\n")
    print(f"report: {os.path.join(out, 'index.html')}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
