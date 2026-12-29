#!/usr/bin/env bash
#
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
#

set -euo pipefail

CPP_DIR="${1:?missing cpp source dir}"
OUT_DIR="${2:?missing output classes dir}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[compile-native-kernels] nvcc not found on PATH; skipping optional native CUDA kernels."
  exit 0
fi

JDK_DIR="${JAVA_HOME:-}"
if [[ -z "${JDK_DIR}" || ! -f "${JDK_DIR}/include/jni.h" ]]; then
  JAVAC_BIN="$(command -v javac || true)"
  if [[ -n "${JAVAC_BIN}" ]]; then
    JDK_DIR="$(dirname "$(dirname "$(readlink -f "${JAVAC_BIN}")")")"
  fi
fi

if [[ -z "${JDK_DIR}" || ! -f "${JDK_DIR}/include/jni.h" ]]; then
  echo "[compile-native-kernels] JNI headers not found; skipping optional native CUDA kernels."
  exit 0
fi

mkdir -p "${OUT_DIR}"

GENCODE_FLAGS=(
  -gencode arch=compute_80,code=sm_80
  -gencode arch=compute_89,code=sm_89
  -gencode arch=compute_90,code=sm_90
  -gencode arch=compute_90,code=compute_90
)
if nvcc --help 2>/dev/null | grep -q "compute_120"; then
  GENCODE_FLAGS+=(-gencode arch=compute_120,code=sm_120)
fi

compile_cu() {
  local src="$1"
  local dst="$2"
  shift 2
  if [[ ! -f "${src}" ]]; then
    return 0
  fi
  if [[ -f "${dst}" && "${dst}" -nt "${src}" ]]; then
    return 0
  fi
  echo "[compile-native-kernels] Compiling $(basename "${src}") -> ${dst}"
  nvcc -std=c++17 -O3 -shared -Xcompiler -fPIC \
    "${GENCODE_FLAGS[@]}" \
    -I"${JDK_DIR}/include" -I"${JDK_DIR}/include/linux" \
    "${src}" "$@" -o "${dst}"
}

compile_cu "${CPP_DIR}/ExactReduction.cu" "${OUT_DIR}/libcudf_spark_exact.so"
compile_cu "${CPP_DIR}/PackedPages.cu" "${OUT_DIR}/libpacked_pages_trusted.so" -ldl

if [[ -f "${CPP_DIR}/PackedPages.cu" && ! -f "${OUT_DIR}/libnvcomp_packed.so" ]]; then
  SEARCH_DIRS=()
  if [[ -n "${NVCOMP_LIB_DIR:-}" ]]; then
    SEARCH_DIRS+=("${NVCOMP_LIB_DIR}")
  fi
  if [[ -n "${NVCOMP_HOME:-}" ]]; then
    SEARCH_DIRS+=("${NVCOMP_HOME}/lib64" "${NVCOMP_HOME}/lib")
  fi
  SEARCH_DIRS+=("/usr/local/cuda/lib64" "/usr/local/lib" "/usr/lib/x86_64-linux-gnu")
  for dir in "${SEARCH_DIRS[@]}"; do
    if [[ -d "${dir}" ]]; then
      for cand in "${dir}"/libnvcomp.so "${dir}"/libnvcomp.so.6 "${dir}"/libnvcomp.so.5; do
        if [[ -e "${cand}" ]]; then
          cp -Lf "${cand}" "${OUT_DIR}/libnvcomp_packed.so"
          echo "[compile-native-kernels] Bundled $(basename "${cand}") -> ${OUT_DIR}/libnvcomp_packed.so"
          break 2
        fi
      done
    fi
  done
fi
