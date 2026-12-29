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

#include <jni.h>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {
constexpr int slots = 32;
constexpr int max_terms = 8;
constexpr int max_cols = 8;
constexpr int max_consts = 8;
constexpr int max_prog_ops = 64;
constexpr int max_keys = 4;
using word = unsigned long long;

struct term_program {
  double const* cols[max_cols];
  double consts[max_consts];
  int prog[max_prog_ops];
  int prog_off[max_terms + 1];
  int num_cols;
  int num_consts;
  int values;
};

__device__ inline double eval_term_cached(
  term_program const& tp, double const* col_vals, int j)
{
  int const start = tp.prog_off[j];
  int const end = tp.prog_off[j + 1];
  if (end == start + 1) {
    int const op0 = tp.prog[start];
    if (op0 >= 0 && op0 < tp.num_cols) return col_vals[op0];
    return tp.consts[op0 - 100];
  }
  double st[4];
  int sp = 0;
  for (int p = start; p < end; ++p) {
    int const op = tp.prog[p];
    if (op >= 100) {
      st[sp++] = tp.consts[op - 100];
    } else if (op >= 0) {
      st[sp++] = col_vals[op];
    } else if (op == -5) {
      st[sp - 1] = -st[sp - 1];
    } else {
      double const b = st[--sp];
      double const a = st[sp - 1];
      st[sp - 1] = (op == -1) ? __dadd_rn(a, b)
                 : (op == -2) ? __dsub_rn(a, b)
                              : __dmul_rn(a, b);
    }
  }
  return st[0];
}

__device__ inline int64_t reduce_signed30_peers(unsigned mask, int val, int peer_cnt)
{
#if __CUDA_ARCH__ >= 800
  uint32_t const biased = static_cast<uint32_t>(val + (1 << 30));
  uint32_t const lo = __reduce_add_sync(mask, biased & 0xffffu);
  uint32_t const hi = __reduce_add_sync(mask, biased >> 16);
  return static_cast<int64_t>((static_cast<uint64_t>(hi) << 16) + lo) -
         (static_cast<int64_t>(peer_cnt) << 30);
#else
  int64_t acc = 0;
  unsigned m = mask;
  while (m != 0u) {
    int const src = __ffs(m) - 1;
    acc += static_cast<int64_t>(__shfl_sync(mask, val, src));
    m &= m - 1u;
  }
  return acc;
#endif
}

__device__ inline double reduce_double_peers(unsigned mask, double val)
{
  if (mask == 0xffffffffu) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
  }
  int const cnt = __popc(mask);
  int const lane = threadIdx.x & 31;
  int const rank = __popc(mask & ((1u << lane) - 1u));
  for (int step = 1; step < cnt; step <<= 1) {
    int const partner = rank + step;
    int const src = (partner < cnt) ? static_cast<int>(__fns(mask, 0, partner + 1)) : lane;
    double const other = __shfl_sync(mask, val, src);
    if (partner < cnt) val += other;
  }
  return val;
}

bool parse_term_program(
  JNIEnv* env, jlongArray cols, jdoubleArray consts, jintArray prog, jintArray prog_off,
  term_program& tp)
{
  tp.num_cols = cols ? env->GetArrayLength(cols) : 0;
  tp.num_consts = consts ? env->GetArrayLength(consts) : 0;
  int const off_len = prog_off ? env->GetArrayLength(prog_off) : 0;
  int const prog_len = prog ? env->GetArrayLength(prog) : 0;
  if (tp.num_cols < 0 || tp.num_cols > max_cols || tp.num_consts < 0 ||
      tp.num_consts > max_consts || off_len < 2 || off_len > max_terms + 1 ||
      prog_len <= 0 || prog_len > max_prog_ops) {
    return false;
  }
  tp.values = off_len - 1;
  if (tp.num_cols > 0) {
    jlong addrs[max_cols]{};
    env->GetLongArrayRegion(cols, 0, tp.num_cols, addrs);
    for (int i = 0; i < tp.num_cols; ++i) {
      if (addrs[i] == 0) return false;
      tp.cols[i] = reinterpret_cast<double const*>(addrs[i]);
    }
  }
  if (tp.num_consts > 0) {
    env->GetDoubleArrayRegion(consts, 0, tp.num_consts, tp.consts);
  }
  env->GetIntArrayRegion(prog, 0, prog_len, tp.prog);
  env->GetIntArrayRegion(prog_off, 0, off_len, tp.prog_off);
  if (env->ExceptionCheck()) return false;
  if (tp.prog_off[0] != 0 || tp.prog_off[tp.values] != prog_len) return false;
  for (int j = 0; j < tp.values; ++j) {
    int const s = tp.prog_off[j];
    int const e = tp.prog_off[j + 1];
    if (s >= e) return false;
    int sp = 0;
    for (int p = s; p < e; ++p) {
      int const op = tp.prog[p];
      if (op >= 100) {
        if (op - 100 >= tp.num_consts || sp >= 4) return false;
        ++sp;
      } else if (op >= 0) {
        if (op >= tp.num_cols || sp >= 4) return false;
        ++sp;
      } else if (op == -5) {
        if (sp < 1) return false;
      } else if (op >= -3 && op <= -1) {
        if (sp < 2) return false;
        --sp;
      } else {
        return false;
      }
    }
    if (sp != 1) return false;
  }
  return true;
}

struct inputs {
  int const* offsets[max_keys];
  unsigned char const* chars[max_keys];
  uint8_t const* mask;
  term_program tp;
  int keys;
};
struct result {
  word tag[slots];
  word count[slots];
  word digits[max_terms][3][slots];
  double sums[max_terms][slots];
  word retry;
};

__global__ void reduce_terms(inputs in, int rows, result* out)
{
  // One private stripe per warp (256 threads = 8 warps) eliminates all shared-memory
  // double atomicCAS contention when peer lanes reduce in registers first.
  constexpr int stripes = 8;
  int const lane = threadIdx.x & 31;
  int const warp_id = threadIdx.x >> 5;
  __shared__ double sums[max_terms][slots][stripes];
  __shared__ word counts[slots];
  __shared__ word tags[slots];
  __shared__ word digits[max_terms][3][slots];
  int const slot_in_block = threadIdx.x % slots;
  int const term = threadIdx.x / slots;
  if (term == 0) counts[slot_in_block] = tags[slot_in_block] = 0;
  if (term < in.tp.values) {
    for (int k = 0; k < 3; ++k) digits[term][k][slot_in_block] = 0;
    for (int k = 0; k < stripes; ++k) sums[term][slot_in_block][k] = 0;
  }
  __syncthreads();
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows;
       i += blockDim.x * gridDim.x) {
    bool const active_row = (in.mask == nullptr) || (in.mask[i] != 0);
    if (active_row) {
      // Pack one ASCII byte per key, with a nonzero prefix for the empty grouping set.
      word key = 1;
      for (int j = 0; j < in.keys; ++j) {
        unsigned char ch;
        if (in.offsets[j] == nullptr) {
          ch = in.chars[j][i];
          if (ch >= 128 || ch == 0) {
            atomicExch(&out->retry, 1ULL);
            key = 0;
            break;
          }
        } else {
          auto const start = in.offsets[j][i];
          if (in.offsets[j][i + 1] != start + 1 || in.chars[j][start] >= 128 ||
              in.chars[j][start] == 0) {
            atomicExch(&out->retry, 1ULL);
            key = 0;
            break;
          }
          ch = in.chars[j][start];
        }
        key = (key << 8) | ch;
      }
      if (key == 0) break;
      // The global dictionary gives all blocks the same slots. Probe once per warp
      // peer group, then accumulate locally to reduce contention on common keys.
      auto const peers = __match_any_sync(__activemask(), key);
      auto const leader = __ffs(peers) - 1;
      unsigned slot = (key * 2654435769U >> 27) & (slots - 1);
      if (lane == leader) {
        for (int tries = 0; tries < slots; ++tries) {
          cuda::atomic_ref<word, cuda::thread_scope_block> entry(tags[slot]);
          auto tag = entry.load(cuda::memory_order_relaxed);
          if (tag == 0) {
            tag = atomicCAS(&out->tag[slot], 0ULL, key);
            entry.store(tag ? tag : key, cuda::memory_order_relaxed);
          }
          if (tag == 0 || tag == key) break;
          if (tries == slots - 1) atomicExch(&out->retry, 1ULL);
          slot = (slot + 1) & (slots - 1);
        }
        atomicAdd(&counts[slot], static_cast<word>(__popc(peers)));
      }
      slot = __shfl_sync(peers, slot, leader);
      auto const slot_peers = __match_any_sync(__activemask(), slot);
      auto const s_leader = __ffs(slot_peers) - 1;
      int const peer_cnt = __popc(slot_peers);
      int const row = static_cast<int>(i);
      double col_vals[max_cols];
      for (int c = 0; c < in.tp.num_cols; ++c) {
        col_vals[c] = in.tp.cols[c][row];
      }
      for (int j = 0; j < in.tp.values; ++j) {
        constexpr double radix = 1073741824.0;
        auto const x = eval_term_cached(in.tp, col_vals, j);
        bool const bad_mag = !(fabs(x) < radix);
        int const high = bad_mag ? 0 : static_cast<int>(x);
        double const frac = bad_mag ? 0.0 : (x - high) * radix;
        int const mid = bad_mag ? 0 : static_cast<int>(frac);
        double const rem = bad_mag ? 0.0 : (frac - mid) * radix;
        int const low = bad_mag ? 0 : static_cast<int>(rem);
        if (bad_mag || low != rem) {
          atomicExch(&out->retry, 1ULL);
        }
        if (peer_cnt == 1) {
          if (high != 0) atomicAdd(&digits[j][0][slot], static_cast<word>(high));
          if (mid != 0) atomicAdd(&digits[j][1][slot], static_cast<word>(mid));
          if (low != 0) atomicAdd(&digits[j][2][slot], static_cast<word>(low));
          sums[j][slot][warp_id] += x;
        } else {
          word const sh = static_cast<word>(reduce_signed30_peers(slot_peers, high, peer_cnt));
          word const sm = static_cast<word>(reduce_signed30_peers(slot_peers, mid, peer_cnt));
          word const sl = static_cast<word>(reduce_signed30_peers(slot_peers, low, peer_cnt));
          double const sx = reduce_double_peers(slot_peers, x);
          if (lane == s_leader) {
            if (sh != 0) atomicAdd(&digits[j][0][slot], sh);
            if (sm != 0) atomicAdd(&digits[j][1][slot], sm);
            if (sl != 0) atomicAdd(&digits[j][2][slot], sl);
            sums[j][slot][warp_id] += sx;
          }
        }
      }
    }
  }
  __syncthreads();
  int const slot = threadIdx.x % slots;
  int const j = threadIdx.x / slots;
  if (counts[slot] > 0) {
    if (j == 0) atomicAdd(&out->count[slot], counts[slot]);
    if (j < in.tp.values) {
      for (int k = 0; k < 3; ++k)
        atomicAdd(&out->digits[j][k][slot], digits[j][k][slot]);
      double total = 0;
      for (int k = 0; k < stripes; ++k) total += sums[j][slot][k];
      atomicAdd(&out->sums[j][slot], total);
    }
  }
}

jlongArray run_reduce_terms(
  JNIEnv* env, jlong stream_ptr, jlong scratch, jlong capacity, jint n, jlong mask_ptr,
  jlongArray offsets, jlongArray chars, term_program const& tp)
{
  static_assert(sizeof(void*) == sizeof(jlong));
  static_assert(sizeof(result) <= 16384);
  inputs in{};
  in.keys = env->GetArrayLength(offsets);
  in.mask = reinterpret_cast<uint8_t const*>(mask_ptr);
  in.tp = tp;
  if (n <= 0 || capacity < static_cast<jlong>(sizeof(result)) || in.keys > max_keys ||
      in.tp.values <= 0 || in.tp.values > max_terms ||
      env->GetArrayLength(chars) != in.keys) return nullptr;
  auto fill = [&](jlongArray src, auto& dst, int cnt) {
    if (cnt == 0 || env->ExceptionCheck()) return;
    jlong addresses[max_keys]{};
    env->GetLongArrayRegion(src, 0, cnt, addresses);
    std::memcpy(dst, addresses, cnt * sizeof(jlong));
  };
  fill(offsets, in.offsets, in.keys);
  fill(chars, in.chars, in.keys);
  if (env->ExceptionCheck()) return nullptr;
  auto* out = reinterpret_cast<result*>(scratch);
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto check = [&](cudaError_t status) {
    if (status == cudaSuccess) return true;
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), cudaGetErrorString(status));
    return false;
  };
  if (!check(cudaMemsetAsync(out, 0, sizeof(result), stream))) return nullptr;
  reduce_terms<<<std::min(2048, 1 + (n - 1) / 256), 256, 0, stream>>>(in, n, out);
  result host;
  if (!check(cudaGetLastError()) ||
      !check(cudaMemcpyAsync(&host, out, sizeof(result), cudaMemcpyDeviceToHost, stream)) ||
      !check(cudaStreamSynchronize(stream)) || host.retry) return nullptr;
  jlong data[slots * (2 + 4 * max_terms)];
  int used = 0;
  for (int i = 0; i < slots; ++i) {
    if (host.count[i] == 0) continue;
    data[used++] = host.tag[i];
    data[used++] = host.count[i];
    for (int j = 0; j < in.tp.values; ++j) {
      for (int k = 0; k < 3; ++k) data[used++] = host.digits[j][k][i];
      std::memcpy(&data[used++], &host.sums[j][i], sizeof(double));
    }
  }
  auto ret = env->NewLongArray(used);
  if (ret != nullptr && used > 0) env->SetLongArrayRegion(ret, 0, used, data);
  return ret;
}
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_ExactReduction_reduce(
  JNIEnv* env, jobject, jlong stream_ptr, jlong scratch, jlong capacity, jint n,
  jlongArray offsets, jlongArray chars, jlongArray terms)
{
  int const cnt = terms ? env->GetArrayLength(terms) : 0;
  if (cnt <= 0 || cnt > max_terms) return nullptr;
  term_program tp{};
  tp.num_cols = cnt;
  tp.values = cnt;
  jlong addrs[max_terms]{};
  env->GetLongArrayRegion(terms, 0, cnt, addrs);
  if (env->ExceptionCheck()) return nullptr;
  for (int j = 0; j < cnt; ++j) {
    if (addrs[j] == 0) return nullptr;
    tp.cols[j] = reinterpret_cast<double const*>(addrs[j]);
    tp.prog[j] = j;
    tp.prog_off[j] = j;
  }
  tp.prog_off[cnt] = cnt;
  return run_reduce_terms(env, stream_ptr, scratch, capacity, n, 0, offsets, chars, tp);
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_ExactReduction_reduceMasked(
  JNIEnv* env, jobject, jlong stream_ptr, jlong scratch, jlong capacity, jint n, jlong mask_ptr,
  jlongArray offsets, jlongArray chars, jlongArray cols, jdoubleArray consts,
  jintArray prog, jintArray prog_off)
{
  term_program tp{};
  if (!parse_term_program(env, cols, consts, prog, prog_off, tp)) return nullptr;
  return run_reduce_terms(env, stream_ptr, scratch, capacity, n, mask_ptr, offsets, chars, tp);
}

namespace {
constexpr int gen_slots = 512;
constexpr int gen_max_groups = 256;

struct gen_inputs {
  int kind[max_keys];
  int64_t data1[max_keys];
  int64_t data2[max_keys];
  uint8_t const* mask;
  term_program tp;
  int keys;
};

struct gen_result {
  word state[gen_slots];
  word count[gen_slots];
  word digits[max_terms][3][gen_slots];
  double sums[max_terms][gen_slots];
  uint32_t active_groups;
  uint32_t retry;
};

__device__ inline uint64_t mix64(uint64_t k)
{
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  return k ^ (k >> 33);
}

__device__ uint64_t hash_gen_row(gen_inputs const& in, int row)
{
  uint64_t h = 0x9e3779b97f4a7c15ULL;
  for (int m = 0; m < in.keys; ++m) {
    int const k = in.kind[m];
    if (k == 1) {
      int32_t const v = reinterpret_cast<int32_t const*>(in.data1[m])[row];
      h = mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(v)));
    } else if (k == 2) {
      uint64_t const v = reinterpret_cast<uint64_t const*>(in.data1[m])[row];
      h = mix64(h ^ v);
    } else {
      auto const* off = reinterpret_cast<int32_t const*>(in.data1[m]);
      int const b = off[row];
      int const len = off[row + 1] - b;
      h = mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(len)));
      if (len > 0 && in.data2[m] != 0) {
        auto const* ch = reinterpret_cast<uint8_t const*>(in.data2[m]) + b;
        int const limit = len < 24 ? len : 24;
        uint64_t w = 0;
        for (int p = 0; p < limit; ++p) {
          w = (w << 8) | ch[p];
          if ((p & 7) == 7) {
            h = mix64(h ^ w);
            w = 0;
          }
        }
        if ((limit & 7) != 0) h = mix64(h ^ w);
        if (len > 24) {
          uint64_t tail = 0;
          for (int p = len - 8; p < len; ++p) tail = (tail << 8) | ch[p];
          h = mix64(h ^ tail);
        }
      }
    }
  }
  return h;
}

__device__ bool equal_gen_rows(gen_inputs const& in, int r1, int r2)
{
  if (r1 == r2) return true;
  for (int m = 0; m < in.keys; ++m) {
    int const k = in.kind[m];
    if (k == 1) {
      auto const* p = reinterpret_cast<int32_t const*>(in.data1[m]);
      if (p[r1] != p[r2]) return false;
    } else if (k == 2) {
      auto const* p = reinterpret_cast<int64_t const*>(in.data1[m]);
      if (p[r1] != p[r2]) return false;
    } else {
      auto const* off = reinterpret_cast<int32_t const*>(in.data1[m]);
      int const b1 = off[r1], len1 = off[r1 + 1] - b1;
      int const b2 = off[r2], len2 = off[r2 + 1] - b2;
      if (len1 != len2) return false;
      if (len1 > 0) {
        auto const* ch = reinterpret_cast<uint8_t const*>(in.data2[m]);
        if (!ch) return false;
        for (int p = 0; p < len1; ++p) {
          if (ch[b1 + p] != ch[b2 + p]) return false;
        }
      }
    }
  }
  return true;
}

__global__ void reduce_general(gen_inputs in, int rows, gen_result* out)
{
  __shared__ int block_exemplar[gen_slots];
  for (int s = threadIdx.x; s < gen_slots; s += blockDim.x) {
    block_exemplar[s] = -1;
  }
  __syncthreads();

  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows;
       i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    if (*reinterpret_cast<uint32_t const volatile*>(&out->retry)) break;
    int const row = static_cast<int>(i);
    if (in.mask == nullptr || in.mask[row] != 0) {
      uint64_t const h = hash_gen_row(in, row);
      unsigned slot = static_cast<unsigned>((h ^ (h >> 32)) & (gen_slots - 1));
      bool matched = false;
      for (int tries = 0; tries < gen_slots; ++tries) {
        cuda::atomic_ref<int, cuda::thread_scope_block> local_ex(block_exemplar[slot]);
        int ex = local_ex.load(cuda::memory_order_relaxed);
        if (ex < 0) {
          word const desired = 2ULL + static_cast<word>(static_cast<uint32_t>(row));
          word const old = atomicCAS(&out->state[slot], 0ULL, desired);
          if (old == 0ULL) {
            if (atomicAdd(&out->active_groups, 1U) >= static_cast<uint32_t>(gen_max_groups)) {
              atomicExch(&out->retry, 1U);
              break;
            }
            ex = row;
          } else {
            ex = static_cast<int>(old - 2ULL);
          }
          local_ex.store(ex, cuda::memory_order_relaxed);
        }
        if (equal_gen_rows(in, row, ex)) {
          matched = true;
          break;
        }
        slot = (slot + 1U) & (gen_slots - 1U);
      }
      if (!matched) {
        atomicExch(&out->retry, 1U);
        break;
      }

      bool row_bad = false;
      int high_arr[max_terms];
      int mid_arr[max_terms];
      int low_arr[max_terms];
      double x_arr[max_terms];
      double col_vals[max_cols];
      for (int c = 0; c < in.tp.num_cols; ++c) {
        col_vals[c] = in.tp.cols[c][row];
      }
      for (int j = 0; j < in.tp.values; ++j) {
        constexpr double radix = 1073741824.0;
        double const x = eval_term_cached(in.tp, col_vals, j);
        bool const ok_mag = fabs(x) < radix;
        int const high = ok_mag ? static_cast<int>(x) : 0;
        double const frac = ok_mag ? (x - high) * radix : 0.0;
        int const mid = ok_mag ? static_cast<int>(frac) : 0;
        double const rem = ok_mag ? (frac - mid) * radix : 0.0;
        int const low = ok_mag ? static_cast<int>(rem) : 0;
        if (!ok_mag || low != rem) row_bad = true;
        high_arr[j] = high;
        mid_arr[j] = mid;
        low_arr[j] = low;
        x_arr[j] = x;
      }

      unsigned const active = __activemask();
      if (__any_sync(active, row_bad)) {
        if (row_bad) atomicExch(&out->retry, 1U);
        break;
      }

      unsigned const peers = __match_any_sync(active, slot);
      int const leader = __ffs(peers) - 1;
      int const lane = threadIdx.x & 31;
      int const peer_cnt = __popc(peers);
      if (lane == leader) {
        atomicAdd(&out->count[slot], static_cast<word>(peer_cnt));
      }
      for (int j = 0; j < in.tp.values; ++j) {
        int64_t sh = high_arr[j];
        int64_t sm = mid_arr[j];
        int64_t sl = low_arr[j];
        double sx = x_arr[j];
        if (peer_cnt > 1) {
          sh = reduce_signed30_peers(peers, high_arr[j], peer_cnt);
          sm = reduce_signed30_peers(peers, mid_arr[j], peer_cnt);
          sl = reduce_signed30_peers(peers, low_arr[j], peer_cnt);
          sx = reduce_double_peers(peers, sx);
        }
        if (lane == leader) {
          if (sh != 0) atomicAdd(&out->digits[j][0][slot], static_cast<word>(sh));
          if (sm != 0) atomicAdd(&out->digits[j][1][slot], static_cast<word>(sm));
          if (sl != 0) atomicAdd(&out->digits[j][2][slot], static_cast<word>(sl));
          atomicAdd(&out->sums[j][slot], sx);
        }
      }
    }
  }
}

jlongArray run_reduce_general(
  JNIEnv* env, jlong stream_ptr, jlong scratch, jlong capacity, jint n, jlong mask_ptr,
  jintArray kinds, jlongArray data1, jlongArray data2, term_program const& tp)
{
  static_assert(sizeof(gen_result) <= 147456);
  gen_inputs in{};
  in.keys = env->GetArrayLength(kinds);
  in.mask = reinterpret_cast<uint8_t const*>(mask_ptr);
  in.tp = tp;
  if (n <= 0 || capacity < static_cast<jlong>(sizeof(gen_result)) || in.keys <= 0 ||
      in.keys > max_keys || in.tp.values <= 0 || in.tp.values > max_terms ||
      env->GetArrayLength(data1) != in.keys || env->GetArrayLength(data2) != in.keys) {
    return nullptr;
  }
  env->GetIntArrayRegion(kinds, 0, in.keys, in.kind);
  env->GetLongArrayRegion(data1, 0, in.keys, reinterpret_cast<jlong*>(in.data1));
  env->GetLongArrayRegion(data2, 0, in.keys, reinterpret_cast<jlong*>(in.data2));
  if (env->ExceptionCheck()) return nullptr;
  for (int m = 0; m < in.keys; ++m) {
    if ((in.kind[m] < 1 || in.kind[m] > 3) || in.data1[m] == 0) return nullptr;
  }
  auto* out = reinterpret_cast<gen_result*>(scratch);
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto check = [&](cudaError_t status) {
    if (status == cudaSuccess) return true;
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), cudaGetErrorString(status));
    return false;
  };
  if (!check(cudaMemsetAsync(out, 0, sizeof(gen_result), stream))) return nullptr;
  reduce_general<<<std::min(2048, 1 + (n - 1) / 256), 256, 0, stream>>>(in, n, out);
  gen_result host;
  if (!check(cudaGetLastError()) ||
      !check(cudaMemcpyAsync(&host, out, sizeof(gen_result), cudaMemcpyDeviceToHost, stream)) ||
      !check(cudaStreamSynchronize(stream)) || host.retry ||
      host.active_groups > static_cast<uint32_t>(gen_max_groups)) {
    return nullptr;
  }
  jlong packed[gen_max_groups * (2 + 4 * max_terms)];
  int used = 0;
  int groups_seen = 0;
  for (int s = 0; s < gen_slots; ++s) {
    if (host.count[s] == 0) continue;
    if (groups_seen >= gen_max_groups || host.state[s] < 2ULL) return nullptr;
    ++groups_seen;
    packed[used++] = static_cast<jlong>(host.state[s] - 2ULL);
    packed[used++] = static_cast<jlong>(host.count[s]);
    for (int j = 0; j < in.tp.values; ++j) {
      for (int k = 0; k < 3; ++k) packed[used++] = static_cast<jlong>(host.digits[j][k][s]);
      std::memcpy(&packed[used++], &host.sums[j][s], sizeof(double));
    }
  }
  auto ret = env->NewLongArray(used);
  if (ret != nullptr && used > 0) env->SetLongArrayRegion(ret, 0, used, packed);
  return ret;
}
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_ExactReduction_reduceGeneral(
  JNIEnv* env, jobject, jlong stream_ptr, jlong scratch, jlong capacity, jint n,
  jintArray kinds, jlongArray data1, jlongArray data2, jlongArray terms)
{
  int const cnt = terms ? env->GetArrayLength(terms) : 0;
  if (cnt <= 0 || cnt > max_terms) return nullptr;
  term_program tp{};
  tp.num_cols = cnt;
  tp.values = cnt;
  jlong addrs[max_terms]{};
  env->GetLongArrayRegion(terms, 0, cnt, addrs);
  if (env->ExceptionCheck()) return nullptr;
  for (int j = 0; j < cnt; ++j) {
    if (addrs[j] == 0) return nullptr;
    tp.cols[j] = reinterpret_cast<double const*>(addrs[j]);
    tp.prog[j] = j;
    tp.prog_off[j] = j;
  }
  tp.prog_off[cnt] = cnt;
  return run_reduce_general(env, stream_ptr, scratch, capacity, n, 0, kinds, data1, data2, tp);
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_ExactReduction_reduceGeneralMasked(
  JNIEnv* env, jobject, jlong stream_ptr, jlong scratch, jlong capacity, jint n, jlong mask_ptr,
  jintArray kinds, jlongArray data1, jlongArray data2, jlongArray cols, jdoubleArray consts,
  jintArray prog, jintArray prog_off)
{
  term_program tp{};
  if (!parse_term_program(env, cols, consts, prog, prog_off, tp)) return nullptr;
  return run_reduce_general(
    env, stream_ptr, scratch, capacity, n, mask_ptr, kinds, data1, data2, tp);
}

namespace {
struct segments {
  int count;
  int invalid;
};

// Reject unsorted input and long runs before allocating the output columns.
__global__ void check_runs(int64_t const* keys, int n, segments* state)
{
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if ((i > 0 && keys[i] < keys[i - 1]) || (i >= 128 && keys[i] == keys[i - 128]))
    atomicExch(&state->invalid, 1);
  if (i == 0 || keys[i] != keys[i - 1]) atomicAdd(&state->count, 1);
}

__global__ void sum_runs(int64_t const* keys, double const* values, int n, segments* state,
                         int64_t* output, int64_t stride)
{
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || (i > 0 && keys[i] == keys[i - 1])) return;
  int64_t high = 0, mid = 0, low = 0;
  double sum = 0.0;
  int end = i;
  do {
    constexpr double radix = 1073741824.0;
    double const x = values[end];
    if (!(fabs(x) < radix)) {
      atomicExch(&state->invalid, 1);
      return;
    }
    int const h = static_cast<int>(x);
    double const frac = (x - h) * radix;
    int const m = static_cast<int>(frac);
    double const rem = (frac - m) * radix;
    int const l = static_cast<int>(rem);
    if (rem != l) {
      atomicExch(&state->invalid, 1);
      return;
    }
    sum += x;
    high += h;
    mid += m;
    low += l;
    ++end;
  } while (end < n && keys[i] == keys[end]);
  auto const pos = atomicAdd(&state->count, 1);
  if (pos >= stride) {
    atomicExch(&state->invalid, 1);
    return;
  }
  output[pos] = keys[i];
  output[pos + stride] = end - i;
  output[pos + 2 * stride] = end - i;
  output[pos + 3 * stride] = high;
  output[pos + 4 * stride] = mid;
  output[pos + 5 * stride] = low;
  output[pos + 6 * stride] = __double_as_longlong(sum);
}

__global__ void check_runs2(
  int64_t const* keys0, int64_t const* keys1, int n, segments* state)
{
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t const k0 = keys0[i];
  if ((i > 0 && k0 < keys0[i - 1]) || (i >= 32 && k0 == keys0[i - 32])) {
    atomicExch(&state->invalid, 1);
    return;
  }
  int64_t const k1 = keys1[i];
  for (int j = i - 1; j >= 0 && keys0[j] == k0; --j) {
    if (keys1[j] == k1) return;
  }
  atomicAdd(&state->count, 1);
}

__global__ void sum_runs2(
  int64_t const* keys0, int64_t const* keys1, double const* values, int n,
  segments* state, int64_t* output, int64_t stride)
{
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t const k0 = keys0[i];
  int64_t const k1 = keys1[i];
  for (int j = i - 1; j >= 0 && keys0[j] == k0; --j) {
    if (keys1[j] == k1) return;
  }
  int64_t high = 0, mid = 0, low = 0, cnt = 0;
  double sum = 0.0;
  for (int end = i; end < n && keys0[end] == k0; ++end) {
    if (keys1[end] != k1) continue;
    constexpr double radix = 1073741824.0;
    double const x = values[end];
    if (!(fabs(x) < radix)) {
      atomicExch(&state->invalid, 1);
      return;
    }
    int const h = static_cast<int>(x);
    double const frac = (x - h) * radix;
    int const m = static_cast<int>(frac);
    double const rem = (frac - m) * radix;
    int const l = static_cast<int>(rem);
    if (rem != l) {
      atomicExch(&state->invalid, 1);
      return;
    }
    sum += x;
    high += h;
    mid += m;
    low += l;
    ++cnt;
  }
  auto const pos = atomicAdd(&state->count, 1);
  if (pos >= stride) {
    atomicExch(&state->invalid, 1);
    return;
  }
  output[pos] = k0;
  output[pos + stride] = k1;
  output[pos + 2 * stride] = cnt;
  output[pos + 3 * stride] = cnt;
  output[pos + 4 * stride] = high;
  output[pos + 5 * stride] = mid;
  output[pos + 6 * stride] = low;
  output[pos + 7 * stride] = __double_as_longlong(sum);
}
}

extern "C" JNIEXPORT jint JNICALL
Java_com_nvidia_spark_rapids_ExactReduction_runs(
  JNIEnv* env, jobject, jlong stream_ptr, jlong scratch, jint n, jlong keys_ptr,
  jlong values_ptr, jlong output, jlong stride)
{
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  static_assert(sizeof(segments) <= 8);
  if (n <= 0 || (output != 0 && stride <= 0)) return 0;
  auto* state = reinterpret_cast<segments*>(scratch);
  auto const* keys = reinterpret_cast<int64_t const*>(keys_ptr);
  auto const blocks = 1 + (n - 1) / 256;
  auto check = [&](cudaError_t status) {
    if (status == cudaSuccess) return true;
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), cudaGetErrorString(status));
    return false;
  };
  if (!check(cudaMemsetAsync(state, 0, sizeof(segments), stream))) return 0;
  if (output == 0) check_runs<<<blocks, 256, 0, stream>>>(keys, n, state);
  else sum_runs<<<blocks, 256, 0, stream>>>(keys, reinterpret_cast<double const*>(values_ptr),
    n, state, reinterpret_cast<int64_t*>(output), stride);
  segments host;
  if (!check(cudaGetLastError()) ||
      !check(cudaMemcpyAsync(&host, state, sizeof(host), cudaMemcpyDeviceToHost, stream)) ||
      !check(cudaStreamSynchronize(stream)) || host.invalid) return 0;
  return host.count;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_nvidia_spark_rapids_ExactReduction_runs2(
  JNIEnv* env, jobject, jlong stream_ptr, jlong scratch, jint n, jlong keys0_ptr, jlong keys1_ptr,
  jlong values_ptr, jlong output, jlong stride)
{
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  static_assert(sizeof(segments) <= 8);
  if (n <= 0 || (output != 0 && stride <= 0)) return 0;
  auto* state = reinterpret_cast<segments*>(scratch);
  auto const* keys0 = reinterpret_cast<int64_t const*>(keys0_ptr);
  auto const* keys1 = reinterpret_cast<int64_t const*>(keys1_ptr);
  auto const blocks = 1 + (n - 1) / 256;
  auto check = [&](cudaError_t status) {
    if (status == cudaSuccess) return true;
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), cudaGetErrorString(status));
    return false;
  };
  if (!check(cudaMemsetAsync(state, 0, sizeof(segments), stream))) return 0;
  if (output == 0) check_runs2<<<blocks, 256, 0, stream>>>(keys0, keys1, n, state);
  else sum_runs2<<<blocks, 256, 0, stream>>>(keys0, keys1,
    reinterpret_cast<double const*>(values_ptr),
    n, state, reinterpret_cast<int64_t*>(output), stride);
  segments host;
  if (!check(cudaGetLastError()) ||
      !check(cudaMemcpyAsync(&host, state, sizeof(host), cudaMemcpyDeviceToHost, stream)) ||
      !check(cudaStreamSynchronize(stream)) || host.invalid) return 0;
  return host.count;
}

namespace {
// A conjunction of signed integer ranges needs just one byte per row. A zero
// width represents IS NOT NULL with no value predicate.
// A binary expression with 63 postfix instructions has at most 32 leaves.
// Its descriptors fit in the kernel argument space and its stack in one register.
constexpr int max_instructions = 63;
// Bitmap descriptors use lower as the base and upper as the membership bits.
constexpr int64_t bitmap_flag = 16;
constexpr int64_t floating_flag = 32;
// A nonzero relation mask compares two columns. The two bound fields
// then hold the right data and validity addresses, respectively.
constexpr int64_t less = 64;
constexpr int64_t equal = 128;
constexpr int64_t greater = 256;
constexpr int64_t relations = less | equal | greater;
constexpr int64_t string_set = 512;
constexpr int64_t prefix = 1024;
constexpr int64_t suffix = 2048;
constexpr int64_t negate = 4096;
constexpr int64_t is_null = 8192;
constexpr int64_t null_safe = 16384;
constexpr int64_t masked_equal = 32768;

// Match Spark's ordering without floating-point arithmetic. The magnitude
// increases up to infinity, then every NaN payload sorts at the same key.
__device__ int64_t floating_key(int64_t bits, bool wide)
{
  auto const magnitude = bits & (wide ? INT64_MAX : INT32_MAX);
  auto const infinity = wide ? 0x7ff0000000000000LL : 0x7f800000;
  if (magnitude > infinity) return INT64_MAX;
  return bits < 0 ? -magnitude : magnitude;
}

__device__ bool valid_at(int64_t validity, int row)
{
  auto const* bits = reinterpret_cast<uint32_t const*>(validity);
  return !bits || (bits[row / 32] & (1u << (row % 32))) != 0;
}

__device__ int64_t key_at(int64_t data, int64_t flags, int row)
{
  bool const wide = (flags & (bitmap_flag - 1)) == 8;
  int64_t const value = wide ? reinterpret_cast<int64_t const*>(data)[row]
                             : reinterpret_cast<int32_t const*>(data)[row];
  return flags & floating_flag ? floating_key(value, wide) : value;
}

template <int capacity>
struct ranges {
  struct bound {
    int64_t data;
    int64_t validity;
    int64_t width;
    int64_t lower;
    int64_t upper;
  } columns[capacity];
};

template <int capacity>
__global__ void filter_ranges(ranges<capacity> input, int count, int rows, int8_t* mask)
{
  int const row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  uint32_t stack = 0;
  bool keep = true;
  for (int i = 0; i < count; ++i) {
    auto const& col = input.columns[i];
    if constexpr (capacity == max_instructions) {
      if (col.width < 0) {
        auto const pair = stack & 3u;
        bool const result = col.width == -1 ? pair == 3u : pair != 0;
        stack = ((stack >> 2) << 1) | result;
        continue;
      }
      keep = true;
    }
    keep &= valid_at(col.validity, row);
    if (capacity == max_instructions && col.width == is_null) {
      keep = !keep;
    } else if (capacity == max_instructions && (col.width & string_set)) {
      // Load this row once for all the needles. Never read across a string
      // boundary, including for empty strings with a null chars buffer.
      auto const* offsets = reinterpret_cast<int32_t const*>(col.data);
      auto const* chars = reinterpret_cast<uint8_t const*>(col.lower);
      int begin = offsets[row];
      int size = offsets[row + 1] - begin;
      // Affix tests have one literal. Leave shorter rows at their actual
      // length so they fail equality without reading into an adjacent row.
      if (col.width & (prefix | suffix)) {
        int const bytes = static_cast<int>(input.columns[i + 1].width);
        if (size > bytes) {
          if (col.width & suffix) begin += size - bytes;
          size = bytes;
        }
      }
      uint64_t lo = 0;
      uint64_t hi = 0;
      if (keep && size <= 16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (j < size) lo |= uint64_t{chars[begin + j]} << (8 * j);
          if (j + 8 < size) hi |= uint64_t{chars[begin + j + 8]} << (8 * j);
        }
      }
      bool found = false;
      for (int j = 0; j < col.upper; ++j) {
        auto const& key = input.columns[++i];
        found |= size == key.width && lo == static_cast<uint64_t>(key.lower) &&
                 hi == static_cast<uint64_t>(key.upper);
      }
      keep &= (col.width & negate) ? !found : found;
    } else if (col.width) {
      auto const value = key_at(col.data, col.width, row);
      if (capacity == max_instructions && (col.width & relations)) {
        auto const rhs = key_at(col.lower, col.width, row);
        auto const outcome = value < rhs ? less : value == rhs ? equal : greater;
        bool const right_valid = valid_at(col.upper, row);
        if (col.width & null_safe) {
          // Two nulls compare equal. Exactly one null passes only negated equality.
          bool const same = keep && right_valid ? outcome == equal : keep == right_valid;
          keep = same == ((col.width & equal) != 0);
        } else {
          keep &= right_valid && (col.width & outcome) != 0;
        }
      } else if (capacity == max_instructions && (col.width & masked_equal)) {
        bool const found = (value & col.lower) == col.upper;
        keep &= (col.width & negate) ? !found : found;
      } else if (capacity == max_instructions && (col.width & bitmap_flag)) {
        // Unsigned subtraction rejects values below the base without signed overflow.
        auto const offset = static_cast<uint64_t>(value) - static_cast<uint64_t>(col.lower);
        bool const found = offset < 64 && ((static_cast<uint64_t>(col.upper) >> offset) & 1u);
        keep &= (col.width & negate) ? !found : found;
      } else {
        bool const found = value >= col.lower && value <= col.upper;
        keep &= (capacity == max_instructions && (col.width & negate)) ? !found : found;
      }
    }
    if constexpr (capacity == max_instructions) stack = (stack << 1) | keep;
  }
  mask[row] = capacity == max_instructions ? (stack & 1u) : keep;
}

template <int capacity>
void launch_filter(
  JNIEnv* env, jlong stream_ptr, jint rows, jlongArray descriptors, jlong output)
{
  static_assert(sizeof(typename ranges<capacity>::bound) == 5 * sizeof(jlong));
  int const size = env->GetArrayLength(descriptors);
  if (rows <= 0 || !output || size <= 0 || size % 5 != 0 || size > 5 * capacity) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "Invalid range filter");
    return;
  }
  jlong data[5 * capacity];
  env->GetLongArrayRegion(descriptors, 0, size, data);
  if (env->ExceptionCheck()) return;
  ranges<capacity> input{};
  std::memcpy(&input, data, size * sizeof(jlong));
  int const count = size / 5;
  if constexpr (capacity == max_instructions) {
    for (int i = 0; i < count; ++i) {
      auto const& col = input.columns[i];
      if (col.width > 0 && (col.width & string_set)) {
        if (col.upper <= 0 || col.upper >= count - i ||
            ((col.width & (prefix | suffix)) &&
             (col.upper != 1 || input.columns[i + 1].width < 0 ||
              input.columns[i + 1].width > 16))) {
          env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "Invalid string set");
          return;
        }
        i += static_cast<int>(col.upper);
      }
    }
  }
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  filter_ranges<<<1 + (rows - 1) / 256, 256, 0, stream>>>(
    input, count, rows, reinterpret_cast<int8_t*>(output));
  auto const status = cudaGetLastError();
  if (status != cudaSuccess) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), cudaGetErrorString(status));
  }
}
}

extern "C" JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_ExactReduction_filterRanges(
  JNIEnv* env, jobject, jlong stream_ptr, jint rows, jlongArray descriptors, jlong output)
{
  launch_filter<max_terms>(env, stream_ptr, rows, descriptors, output);
}

extern "C" JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_ExactReduction_filterPredicateTree(
  JNIEnv* env, jobject, jlong stream_ptr, jint rows, jlongArray descriptors, jlong output)
{
  launch_filter<max_instructions>(env, stream_ptr, rows, descriptors, output);
}
