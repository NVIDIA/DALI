#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare a Google Colab (or any other Jupyter) runtime for running DALI example notebooks.

The script installs the DALI wheel matching the CUDA version available in the runtime, fetches
the DALI version and `DALI_extra <https://github.com/NVIDIA/DALI_extra>`_ test data expected by
the selected DALI revision, and exports ``DALI_EXTRA_PATH`` so that the notebooks can locate it.
For Getting Started, ``--sample-images --skip-dali-extra`` fetches the bundled dog and kitten
images instead and sets ``DALI_SAMPLE_IMAGES_PATH``.

Run it from a notebook cell so that the environment variable is set in the kernel process::

    !curl -sSL https://raw.githubusercontent.com/NVIDIA/DALI/main/docs/examples/colab_setup.py \\
        -o colab_setup.py
    %run colab_setup.py

It can also be run as a regular script (``python colab_setup.py``); in that case it prints the
``export DALI_EXTRA_PATH=...`` command to run afterwards.
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

DALI_REPO = "NVIDIA/DALI"
DALI_EXTRA_URL = "https://github.com/NVIDIA/DALI_extra.git"
RELEASE_INDEX_URL = "https://pypi.nvidia.com"
NIGHTLY_INDEX_URL = (
    "https://developer.download.nvidia.com/compute/redist/nightly"
)
SUPPORTED_CUDA_MAJORS = (12, 13)
URL_TIMEOUT_SECONDS = 30


def _run(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, **kwargs)


def _detect_cuda_major():
    """Detect the CUDA major version supported by the driver via ``nvidia-smi``."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi"], text=True, stderr=subprocess.STDOUT
        )
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(
            "nvidia-smi is not available - DALI requires an attached GPU runtime. In Colab, "
            "select Runtime -> Change runtime type -> Hardware accelerator: GPU."
        ) from e
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    if not match:
        raise RuntimeError(
            f"Could not determine the CUDA version from nvidia-smi output:\n{out}"
        )
    return int(match.group(1))


def _pick_cuda_variant(cuda_major):
    for supported in reversed(SUPPORTED_CUDA_MAJORS):
        if cuda_major >= supported:
            return supported
    raise RuntimeError(
        f"CUDA {cuda_major} driver is too old for DALI, one of CUDA {SUPPORTED_CUDA_MAJORS} "
        "capable drivers is required."
    )


def install_dali(cuda_major=None, version=None, nightly=False):
    """Install the DALI wheel for the given CUDA major version (auto-detected when None)."""
    if cuda_major is None:
        cuda_major = _pick_cuda_variant(_detect_cuda_major())
    if nightly:
        package = f"nvidia-dali-nightly-cuda{cuda_major}0"
        index_url = NIGHTLY_INDEX_URL
    else:
        package = f"nvidia-dali-cuda{cuda_major}0"
        index_url = RELEASE_INDEX_URL
    if version:
        package = f"{package}=={version}"
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--extra-index-url",
            index_url,
            "--upgrade",
            package,
        ]
    )
    return package


def _fetch_dali_text_file(ref, path):
    url = f"https://raw.githubusercontent.com/{DALI_REPO}/{ref}/{path}"
    try:
        with urllib.request.urlopen(
            url, timeout=URL_TIMEOUT_SECONDS
        ) as response:
            return response.read().decode("ascii").strip()
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(
            f"Could not fetch {path} for DALI revision {ref!r} from GitHub. "
            "Check the revision and the runtime's network connection."
        ) from e


def fetch_dali_extra_version(ref):
    """Read ``DALI_EXTRA_VERSION`` from the DALI repository at the given git ref."""
    return _fetch_dali_text_file(ref, "DALI_EXTRA_VERSION")


def fetch_dali_version(ref):
    """Read ``VERSION`` from the DALI repository at the given git ref."""
    return _fetch_dali_text_file(ref, "VERSION")


def resolve_dali_version(ref, version=None, nightly=False):
    """Select the wheel version and channel matching ``ref`` unless explicitly overridden."""
    if version is not None or nightly:
        return version, nightly
    ref_version = fetch_dali_version(ref)
    if ref_version.endswith("dev"):
        return None, True
    return ref_version, False


def resolve_dali_extra_revision(ref, dali_version=None, nightly=False):
    """Select the DALI_extra revision matching the resolved DALI wheel."""
    if dali_version is not None and not nightly:
        return f"v{dali_version.removeprefix('v')}"
    return fetch_dali_extra_version(ref)


def _ensure_git_lfs():
    if shutil.which("git-lfs"):
        return
    install_hint = (
        "Install git-lfs (https://git-lfs.com) and run the setup again."
    )
    if not shutil.which("apt-get") or os.geteuid() != 0:
        raise RuntimeError(
            f"git-lfs is required to fetch DALI_extra. {install_hint}"
        )
    try:
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", "git-lfs"])
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Could not install git-lfs with apt-get. {install_hint}"
        ) from e


def setup_dali_extra(path, revision):
    """Clone DALI_extra into ``path`` (if missing) and check out ``revision``."""
    _ensure_git_lfs()
    _run(["git", "lfs", "install", "--skip-repo"])
    if not os.path.isdir(os.path.join(path, ".git")):
        os.makedirs(path, exist_ok=True)
        _run(["git", "init", "-q", path])
        _run(["git", "-C", path, "remote", "add", "origin", DALI_EXTRA_URL])
    _run(["git", "-C", path, "fetch", "-q", "--depth", "1", "origin", revision])
    _run(["git", "-C", path, "checkout", "-q", "FETCH_HEAD"])
    _run(["git", "-C", path, "lfs", "pull"])
    return os.path.abspath(path)


def setup_sample_images(ref):
    """Fetch only the bundled Getting Started images from a DALI branch, tag or commit."""
    sample_dir = "docs/examples/data/images"
    with tempfile.TemporaryDirectory(
        prefix="dali-sample-checkout-"
    ) as temp_dir:
        _run(["git", "init", "-q", temp_dir])
        git = ["git", "-C", temp_dir]
        _run(
            [
                *git,
                "remote",
                "add",
                "origin",
                f"https://github.com/{DALI_REPO}.git",
            ]
        )
        _run([*git, "sparse-checkout", "set", "--no-cone", f"/{sample_dir}/"])
        _run(
            [
                *git,
                "fetch",
                "-q",
                "--depth",
                "1",
                "--filter=blob:none",
                "--",
                "origin",
                ref,
            ]
        )
        _run([*git, "checkout", "-q", "--detach", "FETCH_HEAD"])
        commit = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True
        ).strip()
        path = Path.cwd() / "dali-sample-images" / commit
        shutil.copytree(Path(temp_dir) / sample_dir, path, dirs_exist_ok=True)
    return path


def _running_in_ipython():
    try:
        get_ipython  # noqa: F821 - defined by IPython/Jupyter kernels
        return True
    except NameError:
        return False


def _default_dali_extra_path():
    # /content is the working directory of Colab runtimes
    base = "/content" if os.path.isdir("/content") else os.getcwd()
    return os.path.join(base, "DALI_extra")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--ref",
        default="main",
        help="DALI git ref (branch, tag or commit) the notebooks come from; used to pick the "
        "matching DALI_extra revision (default: main)",
    )
    parser.add_argument(
        "--dali-version",
        default=None,
        help="DALI wheel version to install (default: VERSION at --ref for releases)",
    )
    parser.add_argument(
        "--nightly",
        action="store_true",
        help="install the latest nightly DALI build (default for development revisions)",
    )
    parser.add_argument(
        "--cuda",
        type=int,
        choices=SUPPORTED_CUDA_MAJORS,
        default=None,
        help="CUDA major version of the DALI wheel (default: detected with nvidia-smi)",
    )
    parser.add_argument(
        "--skip-dali",
        action="store_false",
        dest="install_dali",
        help="do not install DALI (e.g. when it is already installed)",
    )
    parser.add_argument(
        "--dali-extra-path",
        default=_default_dali_extra_path(),
        help="where to clone DALI_extra (default: %(default)s)",
    )
    parser.add_argument(
        "--dali-extra-version",
        default=None,
        help="DALI_extra revision to check out (default: tag matching the resolved DALI release, "
        "or DALI_EXTRA_VERSION at --ref for nightly builds)",
    )
    parser.add_argument(
        "--skip-dali-extra",
        action="store_false",
        dest="fetch_dali_extra",
        help="do not fetch DALI_extra test data",
    )
    parser.add_argument(
        "--sample-images",
        action="store_true",
        help="fetch the Getting Started images at --ref and set DALI_SAMPLE_IMAGES_PATH",
    )
    args = parser.parse_args(argv)

    dali_version = args.dali_version
    nightly = args.nightly
    if args.install_dali or (
        args.fetch_dali_extra and args.dali_extra_version is None
    ):
        dali_version, nightly = resolve_dali_version(
            args.ref, dali_version, nightly
        )

    if args.install_dali:
        package = install_dali(args.cuda, dali_version, nightly)
        print(f"Installed {package}")

    if args.fetch_dali_extra:
        revision = args.dali_extra_version or resolve_dali_extra_revision(
            args.ref, dali_version, nightly
        )
        dali_extra_path = setup_dali_extra(args.dali_extra_path, revision)
        os.environ["DALI_EXTRA_PATH"] = dali_extra_path
        print(f"DALI_extra {revision} is available at {dali_extra_path}")
        if _running_in_ipython():
            print(
                f"DALI_EXTRA_PATH={dali_extra_path} exported to this notebook kernel."
            )
        else:
            print(
                f"Run `export DALI_EXTRA_PATH={dali_extra_path}` before starting Jupyter."
            )

    if args.sample_images:
        path = setup_sample_images(args.ref)
        os.environ["DALI_SAMPLE_IMAGES_PATH"] = str(path)
        print(f"Getting Started images are available at {path}")
        if not _running_in_ipython():
            print(
                f"Run `export DALI_SAMPLE_IMAGES_PATH={shlex.quote(str(path))}` "
                "before starting Jupyter."
            )


if __name__ == "__main__":
    main()
