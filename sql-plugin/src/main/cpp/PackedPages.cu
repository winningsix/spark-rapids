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
#include <jni.h>
#include <nvcomp/snappy.h>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstring>
#include <immintrin.h>

namespace {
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

// Accept one or more non-null RLE definition runs covering the entire optional page.
__device__ int prefix(page p)
{
  if (p.bytes < 6) return 0;
  uint32_t const len = load32(p.src);
  if (len < 2 || len > 64 || len + 4 > uint32_t(p.bytes)) return 0;
  int pos = 4;
  int const end = 4 + int(len);
  int rem = p.rows;
  while (pos < end && rem > 0) {
    uint32_t header = 0;
    int shift = 0;
    uint8_t b = 0;
    do {
      if (pos >= end || shift >= 28) return 0;
      b = p.src[pos++];
      header |= uint32_t(b & 127) << shift;
      shift += 7;
    } while (b & 128);
    if ((header & 1u) != 0u) return 0;
    uint32_t const run = header >> 1;
    if (run == 0 || run > uint32_t(rem) || pos >= end || p.src[pos++] != 1) return 0;
    rem -= int(run);
  }
  return (pos == end && rem == 0) ? end : 0;
}

__device__ inline void store_value(uint8_t* dst, uint8_t const* src, int width)
{
  if (width == 8 && ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 7) == 0) {
    *reinterpret_cast<uint64_t*>(dst) = *reinterpret_cast<uint64_t const*>(src);
  } else if (width == 4 &&
             ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3) == 0) {
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<uint32_t const*>(src);
  } else {
    auto* words = reinterpret_cast<uint32_t*>(dst);
    words[0] = load32(src);
    if (width == 8) words[1] = load32(src + 4);
  }
}

__global__ void unpack_plain(page const* pages, int count, int* bad)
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
  if (!off || off >= p.bytes || int64_t(p.rows) * p.width != p.bytes - off) {
    if (!threadIdx.x) atomicExch(bad, 1);
    return;
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    auto const src = p.src + off + size_t(start + i) * p.width;
    auto* dst = p.dst + size_t(start + i) * p.width;
    store_value(dst, src, p.width);
  }
}

__global__ void unpack_dict(page const* pages, int count, int* bad)
{
  constexpr int batch_cap = 256;
  __shared__ int s_row_end[batch_cap + 1];
  __shared__ int s_src_off[batch_cap];
  __shared__ uint32_t s_meta[batch_cap];
  __shared__ int s_batch_n;
  __shared__ int s_bits;
  __shared__ int s_pos;
  __shared__ int s_row;
  __shared__ int s_state;  // 0 = more batches, 1 = done, -1 = error

  if (blockIdx.x >= unsigned(count)) return;
  page const p = pages[blockIdx.x];

  if (threadIdx.x == 0) {
    int const off = prefix(p);
    if (!off || off >= p.bytes || p.entries <= 0) {
      atomicExch(bad, 1);
      s_state = -1;
    } else {
      int const bits = p.src[off];
      if (bits == 0) {
        if (off + 1 == p.bytes) {
          s_bits = 0;
          s_pos = p.bytes;
          s_row = p.rows;
          s_row_end[0] = 0;
          s_row_end[1] = p.rows;
          s_src_off[0] = 0;
          s_meta[0] = 0u;
          s_batch_n = 1;
          s_state = 1;
        } else {
          s_bits = 0;
          s_pos = off + 1;
          s_row = 0;
          s_state = 0;
        }
      } else if (bits < 1 || bits > 24) {
        atomicExch(bad, 1);
        s_state = -1;
      } else {
        s_bits = bits;
        s_pos = off + 1;
        s_row = 0;
        s_state = 0;
      }
    }
  }
  __syncthreads();
  if (s_state == -1) return;

  while (true) {
    if (s_state == 0) {
      if (threadIdx.x == 0) {
        int pos = s_pos;
        int row = s_row;
        int const bits = s_bits;
        int const val_bytes = (bits + 7) >> 3;
        uint32_t const max_mask = bits == 0 ? 0u : ((1u << bits) - 1u);
        int bn = 0;
        s_row_end[0] = row;
        bool err = false;
        while (bn < batch_cap && pos < p.bytes && row < p.rows) {
          uint32_t header = 0;
          int shift = 0;
          uint8_t b = 0;
          do {
            if (pos >= p.bytes || shift >= 28) {
              err = true;
              break;
            }
            b = p.src[pos++];
            header |= uint32_t(b & 127) << shift;
            shift += 7;
          } while (b & 128);
          if (err) break;
          uint32_t const run = header >> 1;
          if (run == 0) {
            err = true;
            break;
          }
          if (header & 1u) {
            int const rem = p.rows - row;
            if (bits == 0 || run > uint32_t((rem + 7) / 8) ||
                int64_t(run) * bits > p.bytes - pos) {
              err = true;
              break;
            }
            int const take = min(rem, int(run * 8u));
            s_src_off[bn] = pos;
            s_meta[bn] = 0x80000000u;
            row += take;
            pos += int(run) * bits;
            s_row_end[++bn] = row;
          } else {
            if (run > uint32_t(p.rows - row) || pos + val_bytes > p.bytes) {
              err = true;
              break;
            }
            uint32_t idx = 0u;
            if (val_bytes > 0) idx = p.src[pos];
            if (val_bytes > 1) idx |= uint32_t(p.src[pos + 1]) << 8;
            if (val_bytes > 2) idx |= uint32_t(p.src[pos + 2]) << 16;
            if (idx >= uint32_t(p.entries) || idx > max_mask) {
              err = true;
              break;
            }
            s_src_off[bn] = 0;
            s_meta[bn] = idx;
            row += int(run);
            pos += val_bytes;
            s_row_end[++bn] = row;
          }
        }
        if (!err && (pos >= p.bytes || row >= p.rows)) {
          if (pos != p.bytes || row != p.rows) err = true;
        }
        if (err) {
          atomicExch(bad, 1);
          s_state = -1;
        } else {
          s_pos = pos;
          s_row = row;
          s_batch_n = bn;
          if (pos == p.bytes && row == p.rows) s_state = 1;
        }
      }
      __syncthreads();
      if (s_state == -1) return;
    }

    int const bn = s_batch_n;
    if (bn > 0) {
      int const row_lo = s_row_end[0];
      int const row_hi = s_row_end[bn];
      int const bits = s_bits;
      uint32_t const mask = bits == 0 ? 0u : ((1u << bits) - 1u);
      int cur = 0;
      for (int r = row_lo + int(threadIdx.x); r < row_hi; r += int(blockDim.x)) {
        int lo = cur, hi = bn;
        while (hi - lo > 1) {
          int const mid = (lo + hi) >> 1;
          if (s_row_end[mid] <= r) lo = mid;
          else hi = mid;
        }
        cur = lo;
        uint32_t const meta = s_meta[lo];
        uint32_t idx;
        if (meta & 0x80000000u) {
          int const i_in_run = r - s_row_end[lo];
          int const bit_pos = i_in_run * bits;
          // Each decompressed page has at least four bytes of addressable tail padding.
          idx = (load32(p.src + s_src_off[lo] + (bit_pos >> 3)) >> (bit_pos & 7)) & mask;
          if (idx >= uint32_t(p.entries)) {
            atomicExch(bad, 1);
            continue;
          }
        } else {
          idx = meta;
        }
        store_value(p.dst + size_t(r) * p.width, p.dict + size_t(idx) * p.width, p.width);
      }
    }
    __syncthreads();
    if (s_state == 1) break;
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
Java_com_nvidia_spark_rapids_parquet_PackedPages_decode(
  JNIEnv* env, jobject, jlong stream_ptr, jlong scratch, jlong capacity, jlongArray input)
{
  // One descriptor per page: compressed address, compressed and raw byte counts,
  // destination, element width, value count and dictionary page index (-1 for plain).
  constexpr int fields = 7;
  int n = env->GetArrayLength(input) / fields;
  if (n < 1 || n > 32768) return false;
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
  auto device_plain_pages = reinterpret_cast<page*>(reserve(n * sizeof(page)));
  auto device_dict_pages = reinterpret_cast<page*>(reserve(n * sizeof(page)));
  auto bad = reinterpret_cast<int*>(reserve(sizeof(int)));
  size_t const h2d_bytes = offset;
  auto actual = reinterpret_cast<size_t*>(reserve(n * sizeof(size_t)));
  auto status = reinterpret_cast<nvcompStatus_t*>(reserve(n * sizeof(nvcompStatus_t)));
  thread_local std::vector<uint8_t> h2d_stage;
  if (h2d_stage.size() < h2d_bytes) h2d_stage.resize(h2d_bytes);
  std::memset(h2d_stage.data(), 0, h2d_bytes);
  auto* buffers = reinterpret_cast<size_t*>(h2d_stage.data());
  auto* host_plain_pages = reinterpret_cast<page*>(
    h2d_stage.data() + (reinterpret_cast<uint8_t*>(device_plain_pages) - base));
  auto* host_dict_pages = reinterpret_cast<page*>(
    h2d_stage.data() + (reinterpret_cast<uint8_t*>(device_dict_pages) - base));
  int plain_count = 0;
  int dict_count = 0;
  size_t largest = 0, total = 0;
  int plain_blocks = 0;
  for (int i = 0; i < n; ++i) {
    auto a = args.data() + i * fields;
    if (a[1] <= 0 || a[2] <= 0 || a[2] > (1 << 24) || a[5] <= 0 || a[5] > (1 << 24) ||
        (a[4] != 4 && a[4] != 8) || a[6] >= i || a[6] < -1) return false;
    auto ptr = reserve(a[2] + 4);
    if (offset > capacity) return false;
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
    if (a[6] < 0) {
      host_plain_pages[plain_count++] = {ptr, reinterpret_cast<uint8_t*>(a[3]),
        nullptr, 0, int(a[4]), int(a[5]), int(a[2]), plain_blocks};
      plain_blocks += (a[5] + tile - 1) / tile;
    } else {
      auto dict = args.data() + a[6] * fields;
      if (dict[3] || dict[4] != a[4]) return false;
      host_dict_pages[dict_count++] = {ptr, reinterpret_cast<uint8_t*>(a[3]),
        reinterpret_cast<uint8_t*>(buffers[3 * n + a[6]]),
        int(dict[5]), int(a[4]), int(a[5]), int(a[2]), 0};
    }
  }
  auto opts = nvcompBatchedSnappyDecompressDefaultOpts;
  opts.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
  size_t temp = 0;
  if ((!plain_blocks && !dict_count) ||
      nvcompBatchedSnappyDecompressGetTempSizeAsync(n, largest, opts, &temp, total) !=
        nvcompSuccess ||
      temp > capacity - offset) return false;
  auto check = [&](cudaError_t error) {
    if (error == cudaSuccess) return true;
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), cudaGetErrorString(error));
    return false;
  };
  if (!check(cudaMemcpyAsync(base, h2d_stage.data(), h2d_bytes,
                             cudaMemcpyHostToDevice, stream))) return false;
  if (nvcompBatchedSnappyDecompressAsync(reinterpret_cast<void const**>(arrays), arrays + n,
      arrays + 2 * n, actual, n, base + offset, temp, reinterpret_cast<void**>(arrays + 3 * n),
      opts, status, stream) != nvcompSuccess) {
    check(cudaStreamSynchronize(stream));
    return false;
  }
  validate<<<(n + 127) / 128, 128, 0, stream>>>(arrays + 2 * n, actual, status, n, bad);
  if (plain_blocks > 0) {
    unpack_plain<<<plain_blocks, 256, 0, stream>>>(device_plain_pages, plain_count, bad);
  }
  if (dict_count > 0) {
    unpack_dict<<<dict_count, 512, 0, stream>>>(device_dict_pages, dict_count, bad);
  }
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
        if (id >= entries) return false;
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
