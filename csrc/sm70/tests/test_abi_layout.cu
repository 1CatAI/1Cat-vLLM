// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Automated C<->Rust ABI Layout Table Self-Verification Test.
// Validates onecat_abi_layout_table() covers every Onecat*Desc struct cleanly
// with valid sizes, strictly monotonic in-bounds field offsets, and zero
// duplicate struct or field entries.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

int main() {
  static_assert(ONECAT_ABI_VERSION == 20303u,
                "expected 1CatRT 2.0.0 ABI 20303");
  static_assert(sizeof(OnecatMoeSkinnyW2Desc) == 144);
  static_assert(sizeof(OnecatMoeSkinnyNvfp4W2Desc) == 160);
  static_assert(sizeof(OnecatMoeGgufExpertCacheDesc) == 96);
  static_assert(offsetof(OnecatMoeGgufExpertCacheDesc, num_routes) == 72);
  if (onecat_abi_version() != ONECAT_ABI_VERSION) {
    std::fprintf(stderr,
                 "[FAIL] onecat_abi_version() returned %u, expected %u\n",
                 onecat_abi_version(), ONECAT_ABI_VERSION);
    return 1;
  }

  size_t count = 0;
  const OnecatAbiLayoutEntry* table = onecat_abi_layout_table(&count);
  if (table == nullptr || count == 0) {
    std::fprintf(stderr,
                 "[FAIL] onecat_abi_layout_table returned empty/null\n");
    return 1;
  }
  if (onecat_abi_layout_table(nullptr) != table) {
    std::fprintf(stderr,
                 "[FAIL] onecat_abi_layout_table(nullptr) pointer mismatch\n");
    return 1;
  }

  std::set<std::string> seen_structs;
  std::set<std::string> seen_fields;
  std::string cur_struct;
  size_t cur_size = 0;
  size_t prev_offset = 0;
  bool have_prev_field = false;
  size_t num_structs = 0;
  size_t num_fields = 0;

  for (size_t i = 0; i < count; ++i) {
    const OnecatAbiLayoutEntry& e = table[i];
    if (e.struct_name == nullptr || e.struct_name[0] == '\0') {
      std::fprintf(stderr, "[FAIL] entry %zu has empty struct_name\n", i);
      return 1;
    }
    if (e.field_name == nullptr) {
      if (num_structs > 0 && seen_fields.empty()) {
        std::fprintf(stderr, "[FAIL] struct %s has zero fields\n",
                     cur_struct.c_str());
        return 1;
      }
      cur_struct = e.struct_name;
      cur_size = e.size_or_offset;
      if (cur_size == 0) {
        std::fprintf(stderr, "[FAIL] struct %s has size 0\n",
                     cur_struct.c_str());
        return 1;
      }
      if (!seen_structs.insert(cur_struct).second) {
        std::fprintf(stderr, "[FAIL] duplicate struct entry: %s\n",
                     cur_struct.c_str());
        return 1;
      }
      seen_fields.clear();
      have_prev_field = false;
      prev_offset = 0;
      ++num_structs;
    } else {
      if (cur_struct != e.struct_name) {
        std::fprintf(stderr,
                     "[FAIL] entry %zu field %s belongs to %s, expected %s\n",
                     i, e.field_name, e.struct_name, cur_struct.c_str());
        return 1;
      }
      if (!seen_fields.insert(e.field_name).second) {
        std::fprintf(stderr, "[FAIL] duplicate field %s::%s\n",
                     cur_struct.c_str(), e.field_name);
        return 1;
      }
      if (e.size_or_offset >= cur_size) {
        std::fprintf(
            stderr, "[FAIL] field %s::%s offset %zu >= struct size %zu\n",
            cur_struct.c_str(), e.field_name, e.size_or_offset, cur_size);
        return 1;
      }
      if (have_prev_field && e.size_or_offset <= prev_offset) {
        std::fprintf(
            stderr, "[FAIL] non-monotonic offset for %s::%s (%zu <= %zu)\n",
            cur_struct.c_str(), e.field_name, e.size_or_offset, prev_offset);
        return 1;
      }
      prev_offset = e.size_or_offset;
      have_prev_field = true;
      ++num_fields;
    }
  }

  if (num_structs == 0 || seen_fields.empty()) {
    std::fprintf(stderr, "[FAIL] final struct %s has zero fields\n",
                 cur_struct.c_str());
    return 1;
  }

  if (num_structs != 143u) {
    std::fprintf(stderr, "[FAIL] expected 143 guarded ABI structs, got %zu\n",
                 num_structs);
    return 1;
  }
  const char* kRequiredStructs[] = {
      "OnecatDeviceInfo",
      "OnecatBackendInfo",
      "OnecatSmPartitionInfo",
      "OnecatVramPoolStats",
      "OnecatAbiLayoutEntry",
      "OnecatMoeSkinnyW2Desc",
      "OnecatQkNormMropeKvDesc",
      "OnecatDecodeRingAdvanceDesc",
      "OnecatGemmBf16Desc",
      "OnecatMoeNvfp4GroupedDesc",
      "OnecatMoeDenseDesc",
      "OnecatRelPagedAttnDesc",
      "OnecatAttnResStackDesc",
      "OnecatSpecSelectorDesc",
      "OnecatLoopControllerDesc",
      "OnecatMoeNvfp4SoftcapDesc",
      "OnecatSpecRnnMarkovDesc",
      "OnecatDenseLinearExDesc",
      "OnecatLoraBgmvDesc",
      "OnecatDcpSlotMapDesc",
      "OnecatDcpPagedLseDesc",
      "OnecatDcpLseCombineDesc",
      "OnecatMlaRingPrepDesc",
      "OnecatMlaRingCommitDesc",
      "OnecatPagedLatentInt8WriteDesc",
      "OnecatMlaIndexInt8Desc",
      "OnecatMlaTopkLocalDesc",
      "OnecatMlaTopkMergeDesc",
      "OnecatMlaDcpInt8AttnDesc",
      "OnecatMlaDcpCombineDesc",
      "OnecatKvBlockTransferDesc",
      "OnecatMoeMxfp4LatentDesc",
      "OnecatDcpTokenSparseMqaDesc",
      "OnecatGdpStepDesc",
      "OnecatWideResDesc",
      "OnecatMoeSigmoidTopkDesc",
      "OnecatLayerNormDesc",
      "OnecatDsaIndexerPrepDesc",
      "OnecatDcpMqaKvWriteDesc",
      "OnecatCommWideResDesc",
      "OnecatCommMoeRouteSumRmsNormDesc",
      "OnecatMoeGgufExpertCacheDesc",
  };
  for (const char* req : kRequiredStructs) {
    if (seen_structs.find(req) == seen_structs.end()) {
      std::fprintf(stderr, "[FAIL] required ABI struct missing: %s\n", req);
      return 1;
    }
  }

  // Direct compile-time sanity check against representative descriptors across
  // all headers (C ABI <-> C++20 compilation parity).
  static_assert(sizeof(OnecatAbiLayoutEntry) >= 3 * sizeof(size_t),
                "unexpected OnecatAbiLayoutEntry layout");
  static_assert(sizeof(OnecatDeviceInfo) > 0, "empty OnecatDeviceInfo");
  static_assert(sizeof(OnecatSmPartitionInfo) > 0,
                "empty OnecatSmPartitionInfo");
  static_assert(sizeof(OnecatVramPoolStats) > 0, "empty OnecatVramPoolStats");
  static_assert(offsetof(OnecatMoeSkinnyW2Desc, num_experts) >
                    offsetof(OnecatMoeSkinnyW2Desc, top_k),
                "OnecatMoeSkinnyW2Desc::num_experts must follow top_k");
  static_assert(sizeof(OnecatCommRmsNormDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatCommWideResDesc) == 112, "OnecatCommWideResDesc size");
  static_assert(sizeof(OnecatCommMoeRouteSumRmsNormDesc) == 64,
                "OnecatCommMoeRouteSumRmsNormDesc size");
  static_assert(sizeof(OnecatPagedAttnDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatGemmNvfp4Desc) > 0, "empty desc");
  static_assert(sizeof(OnecatMoeFusedDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatMoeMxfp4LatentDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatDcpTokenSparseMqaDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatGdpStepDesc) == 208, "OnecatGdpStepDesc size");
  static_assert(sizeof(OnecatWideResDesc) == 120, "OnecatWideResDesc size");
  static_assert(sizeof(OnecatMoeSigmoidTopkDesc) == 80, "OnecatMoeSigmoidTopkDesc size");
  static_assert(sizeof(OnecatLayerNormDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatDsaIndexerPrepDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatDcpMqaKvWriteDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatRmsNormDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatSpecMarkovDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatGdnStepDesc) > 0, "empty desc");
  static_assert(offsetof(OnecatGdnVerify3In1Desc, o_f32_scratch) >
                    offsetof(OnecatGdnVerify3In1Desc, out_k16),
                "OnecatGdnVerify3In1Desc::o_f32_scratch must follow out_k16");
  static_assert(sizeof(OnecatVisionSdpaDesc) > 0, "empty desc");

  std::printf(
      "[PASS] test_abi_layout: verified %zu ABI structs "
      "(%zu fields, %zu total table entries, abi_ver=%u)\n",
      num_structs, num_fields, count, onecat_abi_version());
  return 0;
}
