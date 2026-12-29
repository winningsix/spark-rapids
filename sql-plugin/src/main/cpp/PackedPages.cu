/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <jni.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {
// ABI-compatible declarations for nvCOMP 5.x and 6.x Snappy batched decompression.
enum nvcompStatus_t : int {
  nvcompSuccess = 0
};

struct nvcompBatchedSnappyDecompressOpts_t {
  int backend;
  int sort_before_hw_decompress;
  char reserved[56];
};

constexpr int kNvcompDecompressBackendCuda = 2;

using GetTempSizeV6Fn = nvcompStatus_t (*)(
  size_t num_chunks,
  size_t max_uncompressed_chunk_bytes,
  nvcompBatchedSnappyDecompressOpts_t decompress_opts,
  size_t* temp_bytes,
  size_t max_total_uncompressed_bytes,
  cudaStream_t stream);

using GetTempSizeV5Fn = nvcompStatus_t (*)(
  size_t num_chunks,
  size_t max_uncompressed_chunk_bytes,
  nvcompBatchedSnappyDecompressOpts_t decompress_opts,
  size_t* temp_bytes,
  size_t max_total_uncompressed_bytes);

using DecompressAsyncFn = nvcompStatus_t (*)(
  void const* const* device_compressed_chunk_ptrs,
  size_t const* device_compressed_chunk_bytes,
  size_t const* device_uncompressed_buffer_bytes,
  size_t* device_uncompressed_chunk_bytes,
  size_t num_chunks,
  void* device_temp_ptr,
  size_t temp_bytes,
  void* const* device_uncompressed_chunk_ptrs,
  nvcompBatchedSnappyDecompressOpts_t decompress_opts,
  nvcompStatus_t* device_statuses,
  cudaStream_t stream);

struct NvcompApi {
  std::mutex mtx;
  bool initialized = false;
  bool available = false;
  GetTempSizeV6Fn get_temp_size_v6 = nullptr;
  GetTempSizeV5Fn get_temp_size_v5 = nullptr;
  DecompressAsyncFn decompress_async = nullptr;

  bool resolve_from(void* handle)
  {
    if (!handle) return false;
    auto dec = reinterpret_cast<DecompressAsyncFn>(
      dlsym(handle, "nvcompBatchedSnappyDecompressAsync"));
    if (!dec) return false;
    auto tmp6 = reinterpret_cast<GetTempSizeV6Fn>(
      dlsym(handle, "nvcompBatchedSnappyDecompressGetTempSize"));
    auto tmp5 = reinterpret_cast<GetTempSizeV5Fn>(
      dlsym(handle, "nvcompBatchedSnappyDecompressGetTempSizeAsync"));
    if (!tmp6 && !tmp5) return false;
    decompress_async = dec;
    get_temp_size_v6 = tmp6;
    get_temp_size_v5 = tmp5;
    available = true;
    return true;
  }

  bool init(char const* explicit_path)
  {
    std::lock_guard<std::mutex> lock(mtx);
    if (available) return true;
    if (explicit_path && explicit_path[0] != '\0') {
      void* h = dlopen(explicit_path, RTLD_LAZY | RTLD_LOCAL);
      if (resolve_from(h)) {
        initialized = true;
        return true;
      }
    }
    if (resolve_from(RTLD_DEFAULT)) {
      initialized = true;
      return true;
    }
    char const* candidates[] = {"libnvcomp.so.6", "libnvcomp.so.5", "libnvcomp.so"};
    for (char const* name : candidates) {
      void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
      if (resolve_from(h)) {
        initialized = true;
        return true;
      }
    }
    initialized = true;
    return false;
  }

  nvcompStatus_t get_temp_size(
    size_t num_chunks,
    size_t max_uncompressed_chunk_bytes,
    nvcompBatchedSnappyDecompressOpts_t opts,
    size_t* temp_bytes,
    size_t max_total_uncompressed_bytes,
    cudaStream_t stream) const
  {
    if (get_temp_size_v6) {
      return get_temp_size_v6(
        num_chunks, max_uncompressed_chunk_bytes, opts, temp_bytes,
        max_total_uncompressed_bytes, stream);
    }
    return get_temp_size_v5(
      num_chunks, max_uncompressed_chunk_bytes, opts, temp_bytes,
      max_total_uncompressed_bytes);
  }
};

NvcompApi& nvcomp_api()
{
  static NvcompApi api;
  return api;
}

// A one-byte literal header can describe at most 63 groups of eight values.
constexpr int tile = 63 * 8;
struct page {
  uint8_t const* src;
  uint8_t* dst;
  uint8_t const* dict;
  int entries;
  int width;
  int rows;
  int bytes;
  int first;
};

__device__ uint32_t load32(uint8_t const* p)
{
  return p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24);
}

// Accept only a single RLE definition run covering the entire optional page.
__device__ int prefix(page p)
{
  if (p.bytes < 6) return 0;
  auto len = load32(p.src);
  if (len < 2 || len > 6 || len + 4 > p.bytes || p.src[3 + len] != 1) return 0;
  unsigned run = unsigned(p.rows) * 2;
  for (int i = 0; i < len - 1; ++i) {
    if (p.src[4 + i] != ((run & 127) | (i + 2 < len ? 128 : 0))) return 0;
    run >>= 7;
  }
  return run == 0 ? 4 + len : 0;
}

__global__ void unpack(page const* pages, int count, int* bad)
{
  int lo = 0, hi = count;
  while (hi - lo > 1) {
    int mid = (hi + lo) / 2;
    if (pages[mid].first <= blockIdx.x) lo = mid;
    else hi = mid;
  }
  auto p = pages[lo];
  int start = (blockIdx.x - p.first) * tile;
  int n = min(tile, p.rows - start);
  int off = prefix(p);
  if (!off || off >= p.bytes) {
    if (!threadIdx.x) atomicExch(bad, 1);
    return;
  }
  int bits = 0;
  if (p.dict) {
    bits = p.src[off++];
    int groups = (n + 7) / 8;
    off += (start / tile) * (1 + 63 * bits);
    int end = off + 1 + groups * bits;
    if (bits < 1 || bits > 24 || end > p.bytes ||
        (start + n == p.rows && end != p.bytes) || p.src[off++] != 2 * groups + 1) {
      if (!threadIdx.x) atomicExch(bad, 1);
      return;
    }
  } else if (int64_t(p.rows) * p.width != p.bytes - off) {
    if (!threadIdx.x) atomicExch(bad, 1);
    return;
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    auto src = p.src + off;
    if (p.dict) {
      // Each decompressed page has at least four bytes of addressable tail padding.
      auto idx = (load32(src + (i * bits / 8)) >> (i * bits % 8)) & ((1u << bits) - 1);
      if (idx >= p.entries) {
        atomicExch(bad, 1);
        continue;
      }
      src = p.dict + idx * p.width;
    } else {
      src += (start + i) * p.width;
    }
    // Dictionary values start on the scratch allocation boundary. Plain
    // pages can also be aligned, depending on the definition run length.
    auto dst = p.dst + (start + i) * p.width;
    if (p.width == 8 && (reinterpret_cast<uintptr_t>(src) & 7) == 0) {
      *reinterpret_cast<uint64_t*>(dst) = *reinterpret_cast<uint64_t const*>(src);
    } else if (p.width == 4 && (reinterpret_cast<uintptr_t>(src) & 3) == 0) {
      *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<uint32_t const*>(src);
    } else {
      auto words = reinterpret_cast<uint32_t*>(dst);
      words[0] = load32(src);
      if (p.width == 8) words[1] = load32(src + 4);
    }
  }
}

__global__ void validate(size_t const* lengths, size_t const* actual,
                         nvcompStatus_t const* status, int n, int* bad)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && (status[i] != nvcompSuccess || lengths[i] != actual[i])) atomicExch(bad, 1);
}
}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_parquet_PackedPages_initNvcomp(
  JNIEnv* env, jobject, jstring path_jstr)
{
  if (path_jstr == nullptr) {
    return nvcomp_api().init(nullptr);
  }
  char const* utf = env->GetStringUTFChars(path_jstr, nullptr);
  if (!utf) return false;
  bool const ok = nvcomp_api().init(utf);
  env->ReleaseStringUTFChars(path_jstr, utf);
  return ok;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_parquet_PackedPages_decode(
  JNIEnv* env, jobject, jlong stream_ptr, jlong scratch, jlong capacity, jlongArray input)
{
  auto& api = nvcomp_api();
  if (!api.available && !api.init(nullptr)) return false;
  // One descriptor per page: compressed address, compressed and raw byte counts,
  // destination, element width, value count and dictionary page index (-1 for plain).
  constexpr int fields = 7;
  int n = env->GetArrayLength(input) / fields;
  if (n < 1 || n > 8192) return false;
  std::vector<jlong> args(n * fields);
  env->GetLongArrayRegion(input, 0, args.size(), args.data());
  if (env->ExceptionCheck()) return false;
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto base = reinterpret_cast<uint8_t*>(scratch);
  size_t offset = 0;
  auto reserve = [&](size_t size) {
    auto old = offset;
    offset += (size + 255) & ~size_t(255);
    return base + old;
  };
  auto arrays = reinterpret_cast<size_t*>(reserve(n * 4 * sizeof(size_t)));
  auto device_pages = reinterpret_cast<page*>(reserve(n * sizeof(page)));
  auto bad = reinterpret_cast<int*>(reserve(sizeof(int)));
  size_t const h2d_bytes = offset;
  auto actual = reinterpret_cast<size_t*>(reserve(n * sizeof(size_t)));
  auto status = reinterpret_cast<nvcompStatus_t*>(reserve(n * sizeof(nvcompStatus_t)));
  thread_local std::vector<uint8_t> h2d_stage;
  if (h2d_stage.size() < h2d_bytes) h2d_stage.resize(h2d_bytes);
  std::memset(h2d_stage.data(), 0, h2d_bytes);
  auto* buffers = reinterpret_cast<size_t*>(h2d_stage.data());
  auto* host_pages = reinterpret_cast<page*>(
    h2d_stage.data() + (reinterpret_cast<uint8_t*>(device_pages) - base));
  int page_count = 0;
  size_t largest = 0, total = 0;
  int blocks = 0;
  for (int i = 0; i < n; ++i) {
    auto a = args.data() + i * fields;
    if (a[1] <= 0 || a[2] <= 0 || a[2] > (1 << 24) || a[5] <= 0 || a[5] > (1 << 24) ||
        (a[4] != 4 && a[4] != 8) || a[6] >= i || a[6] < -1) return false;
    auto ptr = reserve(a[2] + 4);
    if (offset > static_cast<size_t>(capacity)) return false;
    buffers[i] = a[0];
    buffers[n + i] = a[1];
    buffers[2 * n + i] = a[2];
    buffers[3 * n + i] = reinterpret_cast<size_t>(ptr);
    total += a[2];
    largest = std::max(largest, size_t(a[2]));
    if (!a[3]) {
      if (a[2] != a[4] * a[5]) return false;
      continue;
    }
    auto dict = a[6] < 0 ? nullptr : args.data() + a[6] * fields;
    if (dict && (dict[3] || dict[4] != a[4])) return false;
    host_pages[page_count++] = {ptr, reinterpret_cast<uint8_t*>(a[3]),
      dict ? reinterpret_cast<uint8_t*>(buffers[3 * n + a[6]]) : nullptr,
      dict ? int(dict[5]) : 0, int(a[4]), int(a[5]), int(a[2]), blocks};
    blocks += (a[5] + tile - 1) / tile;
  }
  nvcompBatchedSnappyDecompressOpts_t opts{};
  opts.backend = kNvcompDecompressBackendCuda;
  size_t temp = 0;
  if (!blocks ||
      api.get_temp_size(n, largest, opts, &temp, total, stream) != nvcompSuccess ||
      temp > static_cast<size_t>(capacity) - offset) {
    return false;
  }
  auto check = [&](cudaError_t error) {
    if (error == cudaSuccess) return true;
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), cudaGetErrorString(error));
    return false;
  };
  if (!check(cudaMemcpyAsync(base, h2d_stage.data(), h2d_bytes,
                             cudaMemcpyHostToDevice, stream))) return false;
  if (api.decompress_async(reinterpret_cast<void const* const*>(arrays), arrays + n,
      arrays + 2 * n, actual, n, base + offset, temp, reinterpret_cast<void* const*>(arrays + 3 * n),
      opts, status, stream) != nvcompSuccess) {
    check(cudaStreamSynchronize(stream));
    return false;
  }
  validate<<<(n + 127) / 128, 128, 0, stream>>>(arrays + 2 * n, actual, status, n, bad);
  unpack<<<blocks, 256, 0, stream>>>(device_pages, page_count, bad);
  int failed = 1;
  return check(cudaGetLastError()) &&
    check(cudaMemcpyAsync(&failed, bad, sizeof(int), cudaMemcpyDeviceToHost, stream)) &&
    check(cudaStreamSynchronize(stream)) && !failed;
}

namespace {
// Unlike the uniform numeric tiles, small string dictionaries often alternate
// short repeats and literals. Walk the headers once on the host before taking
// the GPU semaphore, emitting one gather index per row.
__attribute__((target("bmi2")))
bool expand_ids(uint8_t const* data, int size, uint8_t* out, int n, int base, int entries)
{
  if (size < 7) return false;
  auto len = uint32_t(data[0]) | (uint32_t(data[1]) << 8) |
             (uint32_t(data[2]) << 16) | (uint32_t(data[3]) << 24);
  if (len < 2 || len > 6 || len + 5 > size || data[len + 3] != 1) return false;
  unsigned defs = n * 2;
  for (int i = 0; i < len - 1; ++i) {
    if (data[4 + i] != ((defs & 127) | (i + 2 < len ? 128 : 0))) return false;
    defs >>= 7;
  }
  int pos = 4 + len;
  int bits = data[pos++];
  if (defs || bits < 1 || bits > 8) return false;
  unsigned mask = (1u << bits) - 1;
  while (pos < size && n > 0) {
    unsigned header = 0;
    int shift = 0;
    do {
      if (pos >= size || shift >= 28) return false;
      header |= unsigned(data[pos] & 127) << shift;
      shift += 7;
    } while (data[pos++] & 128);
    int run = header >> 1;
    if (!run) return false;
    if (header & 1) {
      if (run > (n + 7) / 8 || run * bits > size - pos) return false;
      int take = std::min(n, run * 8);
      int i = 0;
      if (bits <= 4 && entries <= 16) {
        constexpr uint64_t ones = 0x0101010101010101ULL;
        for (; i + 8 <= take && pos + (i / 8) * bits + 4 <= size; i += 8) {
          unsigned packed;
          std::memcpy(&packed, data + pos + (i / 8) * bits, 4);
          auto ids = _pdep_u64(packed, ones * mask);
          if ((ids + ones * (128 - entries)) & (ones * 128)) return false;
          ids += ones * base;
          std::memcpy(out, &ids, 8);
          out += 8;
        }
      }
      for (; i < take; ++i) {
        int off = i * bits;
        auto id = unsigned(data[pos + off / 8]);
        if (off % 8 + bits > 8) id |= unsigned(data[pos + off / 8 + 1]) << 8;
        id = (id >> (off % 8)) & mask;
        if (id >= static_cast<unsigned>(entries)) return false;
        *out++ = base + id;
      }
      n -= take;
      pos += run * bits;
    } else {
      if (run > n || pos >= size || data[pos] >= entries || data[pos] > mask) return false;
      std::fill_n(out, run, base + data[pos++]);
      out += run;
      n -= run;
    }
  }
  return pos == size && n == 0;
}
}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_parquet_PackedPages_expand(
  JNIEnv*, jobject, jlong input, jint size, jlong output, jint n, jint base, jint entries)
{
  if (n <= 0 || n > (1 << 24) || base < 0 || entries <= 0 || entries > 256 - base ||
      !__builtin_cpu_supports("bmi2")) return false;
  return expand_ids(reinterpret_cast<uint8_t const*>(input), size,
                    reinterpret_cast<uint8_t*>(output), n, base, entries);
}

namespace {
__attribute__((target("ssse3,bmi2")))
bool expand_ids_remap(uint8_t const* data, int size, uint8_t* out, int n,
                      uint8_t const* remap, int entries)
{
  if (size < 7) return false;
  auto len = uint32_t(data[0]) | (uint32_t(data[1]) << 8) |
             (uint32_t(data[2]) << 16) | (uint32_t(data[3]) << 24);
  if (len < 2 || len > 6 || len + 5 > size || data[len + 3] != 1) return false;
  unsigned defs = n * 2;
  for (int i = 0; i < len - 1; ++i) {
    if (data[4 + i] != ((defs & 127) | (i + 2 < len ? 128 : 0))) return false;
    defs >>= 7;
  }
  int pos = 4 + len;
  int bits = data[pos++];
  if (defs || bits < 1 || bits > 8) return false;
  unsigned mask = (1u << bits) - 1;
  __m128i const remap_vec = _mm_loadu_si128(reinterpret_cast<__m128i const*>(remap));
  while (pos < size && n > 0) {
    unsigned header = 0;
    int shift = 0;
    do {
      if (pos >= size || shift >= 28) return false;
      header |= unsigned(data[pos] & 127) << shift;
      shift += 7;
    } while (data[pos++] & 128);
    int run = header >> 1;
    if (!run) return false;
    if (header & 1) {
      if (run > (n + 7) / 8 || run * bits > size - pos) return false;
      int take = std::min(n, run * 8);
      int i = 0;
      if (bits <= 4 && entries <= 16) {
        constexpr uint64_t ones = 0x0101010101010101ULL;
        for (; i + 8 <= take && pos + (i / 8) * bits + 4 <= size; i += 8) {
          unsigned packed;
          std::memcpy(&packed, data + pos + (i / 8) * bits, 4);
          auto const ids = _pdep_u64(packed, ones * mask);
          if ((ids + ones * (128 - entries)) & (ones * 128)) return false;
          auto const mapped = static_cast<uint64_t>(_mm_cvtsi128_si64(
            _mm_shuffle_epi8(remap_vec, _mm_cvtsi64_si128(static_cast<long long>(ids)))));
          std::memcpy(out, &mapped, 8);
          out += 8;
        }
      }
      for (; i < take; ++i) {
        int off = i * bits;
        auto id = unsigned(data[pos + off / 8]);
        if (off % 8 + bits > 8) id |= unsigned(data[pos + off / 8 + 1]) << 8;
        id = (id >> (off % 8)) & mask;
        if (id >= static_cast<unsigned>(entries)) return false;
        *out++ = remap[id];
      }
      n -= take;
      pos += run * bits;
    } else {
      if (run > n || pos >= size || data[pos] >= entries || data[pos] > mask) return false;
      std::fill_n(out, run, remap[data[pos++]]);
      out += run;
      n -= run;
    }
  }
  return pos == size && n == 0;
}
}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_parquet_PackedPages_expandRemap(
  JNIEnv* env, jobject, jlong input, jint size, jlong output, jint n, jbyteArray remap_arr)
{
  if (n <= 0 || n > (1 << 24) || remap_arr == nullptr ||
      !__builtin_cpu_supports("ssse3") || !__builtin_cpu_supports("bmi2")) return false;
  auto const entries = env->GetArrayLength(remap_arr);
  if (entries <= 0 || entries > 256) return false;
  uint8_t remap[256]{};
  env->GetByteArrayRegion(remap_arr, 0, entries, reinterpret_cast<jbyte*>(remap));
  if (env->ExceptionCheck()) return false;
  return expand_ids_remap(reinterpret_cast<uint8_t const*>(input), size,
                          reinterpret_cast<uint8_t*>(output), n, remap, entries);
}

namespace {
struct byte_dictionary {
  uint8_t values[256];
};

__global__ void init_offsets(int* offsets, int rows)
{
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  int const base = tid * 4;
  if (base + 4 <= rows && (reinterpret_cast<uintptr_t>(offsets) & 15) == 0) {
    *reinterpret_cast<int4*>(offsets + base) = make_int4(base, base + 1, base + 2, base + 3);
    if (base + 4 == rows) offsets[rows] = rows;
  } else {
    for (int k = 0; k < 4; ++k) {
      int const i = base + k;
      if (i <= rows) offsets[i] = i;
    }
  }
}

__global__ void unpack_bytes(uint8_t* chars, int* offsets, int rows, byte_dictionary dict)
{
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;
  int const base = tid * 4;
  if (base + 4 <= rows && (reinterpret_cast<uintptr_t>(chars) & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(offsets) & 15) == 0) {
    *reinterpret_cast<int4*>(offsets + base) = make_int4(base, base + 1, base + 2, base + 3);
    uint32_t const idx4 = *reinterpret_cast<uint32_t const*>(chars + base);
    uint32_t const out4 = uint32_t(dict.values[idx4 & 0xff]) |
                          (uint32_t(dict.values[(idx4 >> 8) & 0xff]) << 8) |
                          (uint32_t(dict.values[(idx4 >> 16) & 0xff]) << 16) |
                          (uint32_t(dict.values[(idx4 >> 24) & 0xff]) << 24);
    *reinterpret_cast<uint32_t*>(chars + base) = out4;
    if (base + 4 == rows) offsets[rows] = rows;
  } else {
    for (int k = 0; k < 4; ++k) {
      int const i = base + k;
      if (i <= rows) offsets[i] = i;
      if (i < rows) chars[i] = dict.values[chars[i]];
    }
  }
}
}  // namespace

extern "C" JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_parquet_PackedPages_unpackBytes(
  JNIEnv* env, jobject, jlong stream, jlong chars, jlong offsets, jint rows, jbyteArray values)
{
  byte_dictionary dict{};
  auto size = env->GetArrayLength(values);
  if (size < 1 || size > 256) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "Invalid byte dictionary");
    return;
  }
  env->GetByteArrayRegion(values, 0, size, reinterpret_cast<jbyte*>(dict.values));
  if (env->ExceptionCheck()) return;
  // expand_ids already validated the indices. Include the terminal string offset.
  int const threads = (rows + 4) / 4;
  unpack_bytes<<<(threads + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
    reinterpret_cast<uint8_t*>(chars), reinterpret_cast<int*>(offsets), rows, dict);
  auto error = cudaGetLastError();
  if (error != cudaSuccess) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), cudaGetErrorString(error));
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_parquet_PackedPages_initOffsets(
  JNIEnv* env, jobject, jlong stream, jlong offsets, jint rows)
{
  if (rows <= 0 || offsets == 0) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "Invalid offsets args");
    return;
  }
  int const threads = (rows + 4) / 4;
  init_offsets<<<(threads + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
    reinterpret_cast<int*>(offsets), rows);
  auto error = cudaGetLastError();
  if (error != cudaSuccess) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), cudaGetErrorString(error));
  }
}
