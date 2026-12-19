#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
PREFIX=""
BUILD_TYPE="Release"
GENERATOR=""
WITH_PYTHON="AUTO"
WITH_HDF5="ON"
WITH_OPENMP="OFF"
WITH_MPI="OFF"
WITH_CUDA="OFF"
WITH_KOKKOS="OFF"
WITH_TESTS="OFF"
PIP_INSTALL="OFF"
EXTRA_CMAKE_ARGS=()
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

usage() {
  cat <<EOF
Usage: ./install.sh [OPTIONS]

Builds the unified Kosmic monorepo and installs bin/kosmic, C++20 headers,
shared libraries, CMake package configs, pkg-config, and Python modules.

By default, everything is staged into <build-dir>/install so it is ready to
use immediately or re-install to any target path with:
  cmake --install <build-dir> --prefix /your/path
  (or: make -C <build-dir> install)

Options:
  --prefix <PATH>        Install prefix (default: <build-dir>/install)
  --build-dir <DIR>      CMake build directory (default: ./build)
  --build-type <TYPE>    Release | Debug | RelWithDebInfo (default: Release)
  --generator <GEN>      CMake generator (default: Ninja if available, else Unix Makefiles)
  --with-python          Build native C++20 Python extension (kosmic._native)
  --no-python            Disable native Python extension
  --with-hdf5            Enable Kodat HDF5 C++ persistence (default: ON)
  --no-hdf5              Disable Kodat HDF5 C++ persistence
  --with-openmp          Enable OpenMP backend
  --with-mpi             Enable MPI backend
  --with-cuda            Enable CUDA backend
  --with-kokkos          Enable Kokkos backend
  --with-tests           Build and register C++ unit/integration tests
  --pip-install          Also install kosmic-platform into the active Python env
  -j, --jobs <N>         Parallel build jobs (default: ${JOBS})
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)      PREFIX="$2"; shift 2 ;;
    --build-dir)   BUILD_DIR="$2"; shift 2 ;;
    --build-type)  BUILD_TYPE="$2"; shift 2 ;;
    --generator)   GENERATOR="$2"; shift 2 ;;
    --with-python) WITH_PYTHON="ON"; shift ;;
    --no-python)   WITH_PYTHON="OFF"; shift ;;
    --with-hdf5)   WITH_HDF5="ON"; shift ;;
    --no-hdf5)     WITH_HDF5="OFF"; shift ;;
    --with-openmp) WITH_OPENMP="ON"; shift ;;
    --with-mpi)    WITH_MPI="ON"; shift ;;
    --with-cuda)   WITH_CUDA="ON"; shift ;;
    --with-kokkos) WITH_KOKKOS="ON"; shift ;;
    --with-tests)  WITH_TESTS="ON"; shift ;;
    --no-tests)    WITH_TESTS="OFF"; shift ;;
    --pip-install) PIP_INSTALL="ON"; shift ;;
    --cmake-arg)   EXTRA_CMAKE_ARGS+=("$2"); shift 2 ;;
    -j|--jobs)     JOBS="$2"; shift 2 ;;
    -h|--help)     usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

mkdir -p "${BUILD_DIR}"
BUILD_DIR="$(cd "${BUILD_DIR}" && pwd)"

if [[ -z "${PREFIX}" ]]; then
  PREFIX="${BUILD_DIR}/install"
fi

if [[ -z "${GENERATOR}" ]]; then
  if command -v ninja >/dev/null 2>&1; then
    GENERATOR="Ninja"
  else
    GENERATOR="Unix Makefiles"
  fi
fi

if [[ "${WITH_PYTHON}" == "AUTO" ]]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy, sysconfig, pathlib; assert pathlib.Path(sysconfig.get_paths()['include'], 'Python.h').is_file()" >/dev/null 2>&1; then
    WITH_PYTHON="ON"
  else
    WITH_PYTHON="OFF"
  fi
fi

echo "==> Configuring Kosmic unified build"
echo "    Source dir      : ${SCRIPT_DIR}"
echo "    Build dir       : ${BUILD_DIR}"
echo "    Install prefix  : ${PREFIX}"
echo "    Generator       : ${GENERATOR}"
echo "    Build type      : ${BUILD_TYPE}"
echo "    Python _native  : ${WITH_PYTHON}"
echo "    HDF5            : ${WITH_HDF5}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
  -G "${GENERATOR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
  -DKOSMIC_BUILD_TESTS="${WITH_TESTS}" \
  -DKOSMIC_BUILD_PYTHON_BINDINGS="${WITH_PYTHON}" \
  -DKOSMIC_WITH_HDF5="${WITH_HDF5}" \
  -DKOSMIC_WITH_OPENMP="${WITH_OPENMP}" \
  -DKOSMIC_WITH_MPI="${WITH_MPI}" \
  -DKOSMIC_WITH_CUDA="${WITH_CUDA}" \
  -DKOSMIC_WITH_KOKKOS="${WITH_KOKKOS}"

echo "==> Building Kosmic (${JOBS} jobs)"
cmake --build "${BUILD_DIR}" -j "${JOBS}"

if [[ "${WITH_TESTS}" == "ON" ]]; then
  echo "==> Running CTest suite"
  ctest --test-dir "${BUILD_DIR}" --output-on-failure
fi

echo "==> Installing into ${PREFIX}"
cmake --install "${BUILD_DIR}" --prefix "${PREFIX}"

if [[ "${PIP_INSTALL}" == "ON" ]]; then
  echo "==> Installing kosmic-platform into active Python environment"
  python3 -m pip install --no-build-isolation --no-deps -e "${SCRIPT_DIR}"
fi

echo ""
echo "Kosmic installed successfully to: ${PREFIX}"
echo "  CLI binary   : ${PREFIX}/bin/kosmic"
echo "  Headers      : ${PREFIX}/include/Kosmic  &  ${PREFIX}/include/Kodat"
echo "  Libraries    : ${PREFIX}/lib (or lib64)"
echo "  CMake config : ${PREFIX}/lib/cmake/kosmic"
echo ""
echo "To use immediately in bash/zsh:"
echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
echo "  export KOSMIC_PREFIX=\"${PREFIX}\""
echo ""
echo "To install from this build into another specific path:"
echo "  cmake --install \"${BUILD_DIR}\" --prefix /your/target/path"
