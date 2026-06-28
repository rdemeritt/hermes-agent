#!/usr/bin/env python3
"""Local stand-in for ``ssh`` to test :func:`build_remote_command`'s remote scrub.

Invocation mirrors ``ssh [opts] <host> <remote-command-string>``. We ignore the
ssh options and host and execute the FINAL argument as a shell command on this
(local) machine, so the embedded ``env -u ... -- <adapter>`` actually runs in a
real shell. That scrubs the billing vars on the simulated "remote" side before
the adapter (the mock) ever sees them — exactly what real ssh + the remote shell
would do. stdin/stdout/stderr are inherited so the ACP protocol passes through
transparently.
"""

import subprocess
import sys

if __name__ == "__main__":
    remote_cmd = sys.argv[-1]
    sys.exit(subprocess.call(remote_cmd, shell=True))
