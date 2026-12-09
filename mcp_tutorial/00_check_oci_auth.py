"""Check that the OCI CLI is installed and the session token login works for the default profile."""

import shutil
import subprocess
import sys


def main() -> int:
    oci = shutil.which("oci")
    if not oci:
        print("OCI CLI not found. Install it with: python -m pip install oci-cli")
        return 1

    print(f"OCI CLI: {oci}")
    result = subprocess.run(
        # The MCP server uses session token auth, so the check uses it too.
        [oci, "iam", "region", "list", "--auth", "security_token", "--query", "data[0].name", "--raw-output"],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        print(result.stderr.strip() or "OCI authentication check failed.")
        print("Log in with: oci session authenticate --profile-name DEFAULT")
        return result.returncode

    print(f"OCI session login works. First region in list: {result.stdout.strip()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
