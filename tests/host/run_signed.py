#!/usr/bin/env python3
"""Ad-hoc sign a native test before exec on macOS.

The x86_64 macOS 26 kernel can leave a large unsigned LLVM-linked test in an
uninterruptible dyld wait. Signing the test in its build directory makes the
test reproducible without changing any source or product binary.
"""

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: run_signed.py <executable> [arguments...]", file=sys.stderr)
        return 64
    executable = os.path.abspath(sys.argv[1])
    if sys.platform == "darwin":
        subprocess.run(
            ["/usr/bin/codesign", "--force", "--sign", "-", executable],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    os.execv(executable, [executable, *sys.argv[2:]])
    return 127


if __name__ == "__main__":
    raise SystemExit(main())
