#!/bin/bash

set -o xtrace
set -e

source /root/miniconda3/bin/activate

if [ -z "${CUDA_VERSION_MAJOR}" ]; then
  echo "CUDA_VERSION_MAJOR must be set (e.g. 12 or 13)" >&2
  exit 1
fi
if [ "${CUDA_VERSION_MAJOR}" -eq 13 ]; then
  export METAL_YAML=linux_64_c_stdlib_version2.28cuda_compiler_version13.4cxx_compiler_version15.yaml
  export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-13.4}"
elif [ "${CUDA_VERSION_MAJOR}" -eq 12 ]; then
  export METAL_YAML=linux_64_c_stdlib_version2.17cuda_compiler_version12.9cxx_compiler_version14.yaml
  export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-12.9}"
else
  echo "CUDA_VERSION_MAJOR must be 12 or 13, got: ${CUDA_VERSION_MAJOR}" >&2
  exit 1
fi

export DALI_VERSION="$(tr -d '\r\n' < /opt/dali/VERSION)"
export NVIDIA_DALI_BUILD_FLAVOR="${NVIDIA_DALI_BUILD_FLAVOR:-}"
export DALI_TIMESTAMP="${DALI_TIMESTAMP:-}"
export NVIDIA_BUILD_ID="${NVIDIA_BUILD_ID:-0}"

if [[ ! "${DALI_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+[[:alnum:].]*$ ]]; then
  echo "Invalid DALI version in /opt/dali/VERSION: ${DALI_VERSION}" >&2
  exit 1
fi
if [[ -n "${NVIDIA_DALI_BUILD_FLAVOR}" && ! "${DALI_TIMESTAMP}" =~ ^[0-9]{8}$ ]]; then
  echo "DALI_TIMESTAMP must use YYYYMMDD format when NVIDIA_DALI_BUILD_FLAVOR is set" >&2
  exit 1
fi
if [[ ! "${NVIDIA_BUILD_ID}" =~ ^[0-9]+$ ]]; then
  echo "NVIDIA_BUILD_ID must be a non-negative integer" >&2
  exit 1
fi

cd /opt/
git clone https://github.com/conda-forge/nvidia-dali-python-feedstock

cd nvidia-dali-python-feedstock
if [ -n "${DALI_FEEDSTOCK_SHA}" ]; then
  git checkout ${DALI_FEEDSTOCK_SHA}
fi

echo "Using nvidia-dali-python-feedstock at $(git rev-parse HEAD)"

# Replace values conda-forge bumps on every release/rebuild with the placeholders the patch expects
sed -i -E \
  -e 's/^(\s*version: )".*"/\1"@VERSION@"/' \
  -e 's/^(\s*number: ).*/\1@BUILD_NUMBER@/' \
  -e 's/^(\s*sha256: ).*/\1@SHA256@/' \
  recipe/recipe.yaml

# Adapt the current feedstock for building from the local DALI checkout. The patch removes
# release-tarball-only sources and patches, clears vendored include directories before the
# feedstock creates conda include symlinks and enables DALI's conda build configuration.
git apply --check /opt/dali/conda/nvidia-dali-python-feedstock.patch
git apply /opt/dali/conda/nvidia-dali-python-feedstock.patch

# Use the local DALI checkout instead of downloading the release tarball.
RECIPE=recipe/recipe.yaml
sed -i 's|  - url: https://github.com/NVIDIA/DALI/archive/refs/tags/v${{ version }}.tar.gz|  - path: /opt/dali|' "${RECIPE}"
grep -q 'path: /opt/dali' "${RECIPE}" || { echo "Recipe patch failed: path: /opt/dali not found" >&2; exit 1; }
grep -q 'github.com/NVIDIA/DALI/archive' "${RECIPE}" && \
  { echo "Recipe patch failed: DALI tarball URL still present" >&2; exit 1; }

sed -i '/path: \/opt\/dali/a\    use_gitignore: false' "${RECIPE}"
grep -q 'use_gitignore: false' "${RECIPE}" || \
  { echo "Recipe patch failed: use_gitignore: false not found" >&2; exit 1; }

# The builder has no GPU, so set the __cuda (per CUDA variant above) and __cuda_arch virtual
# packages the way conda-forge-ci-setup does. libcvcuda >= 0.19 depends on cuda-arch; without
# __cuda_arch only the CUDA 13 cuda-arch variant is installable, so CUDA 12 builds fail to solve.
export CONDA_OVERRIDE_CUDA_ARCH="${CONDA_OVERRIDE_CUDA_ARCH:-999.0}"

rattler-build build --recipe $(pwd)/recipe -m  $(pwd)/.ci_support/${METAL_YAML} \
                    --target-platform linux-64 --extra-meta flow_run_id=${NVIDIA_BUILD_ID:-0} \
                    --extra-meta remote_url= --extra-meta sha=${GIT_SHA}

# Copying the artifacts from conda prefix
mkdir -p /opt/dali/conda/artifacts/
cp output/linux-64/*.conda /opt/dali/conda/artifacts/
