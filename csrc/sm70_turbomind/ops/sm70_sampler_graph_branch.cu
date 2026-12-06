// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda.h>

#include <cstdint>
#include <cstring>
#include <set>
#include <optional>
#include <vector>

#if CUDART_VERSION >= 12080
namespace {

cudaError_t validate_sampler_child(cudaGraph_t graph) {
  size_t count = 0;
  auto status = cudaGraphGetNodes(graph, nullptr, &count);
  if (status != cudaSuccess) return status;
  std::vector<cudaGraphNode_t> nodes(count);
  status = cudaGraphGetNodes(graph, nodes.data(), &count);
  if (status != cudaSuccess) return status;
  for (auto node : nodes) {
    cudaGraphNodeType type;
    status = cudaGraphNodeGetType(node, &type);
    if (status != cudaSuccess) return status;
    switch (type) {
      case cudaGraphNodeTypeKernel:
      case cudaGraphNodeTypeMemcpy:
      case cudaGraphNodeTypeMemset:
      case cudaGraphNodeTypeEmpty:
        break;
      case cudaGraphNodeTypeGraph: {
        cudaGraph_t child;
        status = cudaGraphChildGraphNodeGetGraph(node, &child);
        if (status != cudaSuccess) return status;
        status = validate_sampler_child(child);
        if (status != cudaSuccess) return status;
        break;
      }
      default:
        // Conditional bodies cannot contain event or host nodes. Reject
        // captured collectives with those nodes before modifying the parent.
        return cudaErrorNotSupported;
    }
  }
  return cudaSuccess;
}

__global__ void set_sampler_branch(cudaGraphConditionalHandle ref_handle,
                                   cudaGraphConditionalHandle cmp_handle,
                                   const bool* flags, int count,
                                   int64_t* counters) {
  if (threadIdx.x == 0) {
    bool use_reference = false;
    for (int i = 0; i < count; ++i) {
      use_reference |= flags[i];
    }
    // Two size=1 IF nodes: a size=2 IF-ELSE node skips the ELSE body on
    // V100 with driver 575.57.08.
    cudaGraphSetConditional(ref_handle, use_reference ? 1u : 0u);
    cudaGraphSetConditional(cmp_handle, use_reference ? 0u : 1u);
    if (counters) {
      atomicAdd(reinterpret_cast<unsigned long long*>(counters) +
                    static_cast<int>(use_reference),
                1ULL);
    }
  }
}

}  // namespace
#endif

// Remove only a captured NCCL all-gather stream bridge. Explicit
// predecessor/successor edges retain the collective's place in this
// caller-owned child graph; the parent conditional node orders the complete
// child against prefix work.
int64_t sm70_sampler_graph_prepare_collective(torch::Tensor flags,
                                              int64_t graph_handle) {
  TORCH_CHECK(flags.is_cuda() && graph_handle);
#if CUDART_VERSION < 12080
  return static_cast<int64_t>(cudaErrorNotSupported);
#else
  const at::cuda::OptionalCUDAGuard guard(device_of(flags));
  const auto graph = reinterpret_cast<cudaGraph_t>(graph_handle);
  size_t count = 0;
  auto status = cudaGraphGetNodes(graph, nullptr, &count);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  std::vector<cudaGraphNode_t> nodes(count);
  status = cudaGraphGetNodes(graph, nodes.data(), &count);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  struct EventBridge {
    cudaGraphNode_t node;
    bool wait;
    std::vector<cudaGraphNode_t> before, after;
  };
  std::vector<EventBridge> bridges;
  auto adjacent = [](cudaGraphNode_t node, bool predecessors,
                     std::vector<cudaGraphNode_t>& result) {
    size_t size = 0;
    auto get = predecessors ? cudaGraphNodeGetDependencies
                            : cudaGraphNodeGetDependentNodes;
    auto error = get(node, nullptr, &size);
    if (error != cudaSuccess) return error;
    result.resize(size);
    return size ? get(node, result.data(), &size) : cudaSuccess;
  };
  auto is_allgather = [](cudaGraphNode_t node) {
    cudaGraphNodeType type;
    if (cudaGraphNodeGetType(node, &type) != cudaSuccess ||
        type != cudaGraphNodeTypeKernel)
      return false;
    CUDA_KERNEL_NODE_PARAMS params{};
    const char* name = nullptr;
    return cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node),
                                      &params) == CUDA_SUCCESS &&
           cuFuncGetName(&name, params.func) == CUDA_SUCCESS && name &&
           // Driver names may include the C++ mangling prefix.
           std::strstr(name, "ncclDevKernel_AllGather_");
  };
  // NCCL puts one wait at its captured stream's start, then a record after
  // each collective. Ordinary producer/consumer kernels can also be direct
  // dependencies of the collective; they must not be rejected or removed.
  for (auto node : nodes) {
    cudaGraphNodeType type;
    status = cudaGraphNodeGetType(node, &type);
    if (status != cudaSuccess) return static_cast<int64_t>(status);
    if (type == cudaGraphNodeTypeWaitEvent ||
        type == cudaGraphNodeTypeEventRecord) {
      EventBridge bridge{node, type == cudaGraphNodeTypeWaitEvent, {}, {}};
      status = adjacent(node, true, bridge.before);
      if (status != cudaSuccess) return static_cast<int64_t>(status);
      status = adjacent(node, false, bridge.after);
      if (status != cudaSuccess) return static_cast<int64_t>(status);
      bridges.push_back(std::move(bridge));
    } else if (type == cudaGraphNodeTypeGraph) {
      cudaGraph_t child;
      status = cudaGraphChildGraphNodeGetGraph(node, &child);
      if (status != cudaSuccess) return static_cast<int64_t>(status);
      status = validate_sampler_child(child);
      if (status != cudaSuccess) return static_cast<int64_t>(status);
    } else if (type != cudaGraphNodeTypeKernel &&
               type != cudaGraphNodeTypeMemcpy &&
               type != cudaGraphNodeTypeMemset &&
               type != cudaGraphNodeTypeEmpty) {
      return static_cast<int64_t>(cudaErrorNotSupported);
    }
  }
  auto find_event = [&bridges](cudaGraphNode_t node) -> const EventBridge* {
    for (const auto& bridge : bridges) {
      if (bridge.node == node) return &bridge;
    }
    return nullptr;
  };
  // Validate all events before mutation. A root wait must feed an identified
  // all-gather. Every record must come from one; only another all-gather or
  // its validated stream-start wait can consume that record.
  for (const auto& bridge : bridges) {
    if (bridge.wait) {
      if (bridge.after.size() != 1 || !is_allgather(bridge.after[0]))
        return static_cast<int64_t>(cudaErrorNotSupported);
      for (auto node : bridge.before) {
        auto event = find_event(node);
        if (!event || event->wait)
          return static_cast<int64_t>(cudaErrorNotSupported);
      }
    } else {
      if (bridge.before.size() != 1 || !is_allgather(bridge.before[0]))
        return static_cast<int64_t>(cudaErrorNotSupported);
      for (auto node : bridge.after) {
        auto event = find_event(node);
        if (!is_allgather(node) && (!event || !event->wait))
          return static_cast<int64_t>(cudaErrorNotSupported);
      }
    }
  }
  std::set<std::pair<cudaGraphNode_t, cudaGraphNode_t>> edges;
  for (const auto& bridge : bridges) {
    for (auto before : bridge.before) {
      if (auto event = find_event(before)) before = event->before[0];
      for (auto after : bridge.after) {
        if (auto event = find_event(after)) after = event->after[0];
        if (before == after) return static_cast<int64_t>(cudaErrorNotSupported);
        edges.emplace(before, after);
      }
    }
  }
  for (const auto& edge : edges) {
    std::vector<cudaGraphNode_t> existing;
    status = adjacent(edge.first, false, existing);
    if (status != cudaSuccess) return static_cast<int64_t>(status);
    bool present = false;
    for (auto node : existing) present |= node == edge.second;
    if (present) continue;
    status = cudaGraphAddDependencies(graph, &edge.first, &edge.second, 1);
    if (status != cudaSuccess) return static_cast<int64_t>(status);
  }
  for (const auto& bridge : bridges) {
    status = cudaGraphDestroyNode(bridge.node);
    if (status != cudaSuccess) return static_cast<int64_t>(status);
  }
  return static_cast<int64_t>(validate_sampler_child(graph));
#endif
}

// Mutate only an uninstantiated, caller-owned parent graph. A nonzero status
// means the caller must discard this graph and retain its existing sampler.
// The flags and both captured child graphs must outlive parent graph replay.
int64_t sm70_sampler_graph_attach_branch(
    torch::Tensor flags, int64_t parent_handle, int64_t reference_handle,
    int64_t compact_handle, std::optional<torch::Tensor> counters) {
  TORCH_CHECK(flags.is_cuda() && flags.scalar_type() == torch::kBool &&
                  flags.is_contiguous() && flags.numel() > 0 &&
                  flags.numel() <= 64,
              "sampler graph flags must be 1..64 contiguous CUDA booleans");
  TORCH_CHECK(parent_handle && reference_handle && compact_handle,
              "sampler graph handles must be nonzero");
  if (counters) {
    TORCH_CHECK(counters->device() == flags.device() &&
                    counters->scalar_type() == torch::kInt64 &&
                    counters->is_contiguous() && counters->numel() == 2,
                "sampler graph counters must be two device int64 values");
  }
#if CUDART_VERSION < 12080
  return static_cast<int64_t>(cudaErrorNotSupported);
#else
  const at::cuda::OptionalCUDAGuard guard(device_of(flags));
  cudaStreamCaptureStatus capture_status;
  auto status =
      cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &capture_status);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  TORCH_CHECK(capture_status == cudaStreamCaptureStatusNone,
              "attach sampler branches after ending stream capture");
  const auto parent = reinterpret_cast<cudaGraph_t>(parent_handle);
  const auto reference = reinterpret_cast<cudaGraph_t>(reference_handle);
  const auto compact = reinterpret_cast<cudaGraph_t>(compact_handle);
  status = validate_sampler_child(reference);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  status = validate_sampler_child(compact);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  size_t node_count = 0;
  status = cudaGraphGetNodes(parent, nullptr, &node_count);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  std::vector<cudaGraphNode_t> nodes(node_count), leaves;
  status = cudaGraphGetNodes(parent, nodes.data(), &node_count);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  for (auto node : nodes) {
    size_t dependents = 0;
    status = cudaGraphNodeGetDependentNodes(node, nullptr, &dependents);
    if (status != cudaSuccess) return static_cast<int64_t>(status);
    if (dependents == 0) leaves.push_back(node);
  }

  cudaGraphConditionalHandle ref_condition;
  status = cudaGraphConditionalHandleCreate(&ref_condition, parent, 0,
                                            cudaGraphCondAssignDefault);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  cudaGraphConditionalHandle cmp_condition;
  status = cudaGraphConditionalHandleCreate(&cmp_condition, parent, 0,
                                            cudaGraphCondAssignDefault);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  const bool* data = flags.data_ptr<bool>();
  int count = static_cast<int>(flags.numel());
  int64_t* counter_data = counters ? counters->data_ptr<int64_t>() : nullptr;
  void* arguments[] = {&ref_condition, &cmp_condition, &data, &count,
                       &counter_data};
  cudaGraphNodeParams setter_params{};
  setter_params.type = cudaGraphNodeTypeKernel;
  setter_params.kernel.func = reinterpret_cast<void*>(set_sampler_branch);
  setter_params.kernel.gridDim = dim3(1);
  setter_params.kernel.blockDim = dim3(32);
  setter_params.kernel.kernelParams = arguments;
  cudaGraphNode_t setter;
  status = cudaGraphAddNode(&setter, parent, leaves.data(), leaves.size(),
                            &setter_params);
  if (status != cudaSuccess) return static_cast<int64_t>(status);

  cudaGraphNodeParams ref_branch_params{};
  ref_branch_params.type = cudaGraphNodeTypeConditional;
  ref_branch_params.conditional.handle = ref_condition;
  ref_branch_params.conditional.type = cudaGraphCondTypeIf;
  ref_branch_params.conditional.size = 1;
  cudaGraphNode_t ref_branch;
  status =
      cudaGraphAddNode(&ref_branch, parent, &setter, 1, &ref_branch_params);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  cudaGraphNode_t ref_child;
  status = cudaGraphAddChildGraphNode(
      &ref_child, ref_branch_params.conditional.phGraph_out[0], nullptr, 0,
      reference);
  if (status != cudaSuccess) return static_cast<int64_t>(status);

  cudaGraphNodeParams cmp_branch_params{};
  cmp_branch_params.type = cudaGraphNodeTypeConditional;
  cmp_branch_params.conditional.handle = cmp_condition;
  cmp_branch_params.conditional.type = cudaGraphCondTypeIf;
  cmp_branch_params.conditional.size = 1;
  cudaGraphNode_t cmp_branch;
  status =
      cudaGraphAddNode(&cmp_branch, parent, &ref_branch, 1, &cmp_branch_params);
  if (status != cudaSuccess) return static_cast<int64_t>(status);
  cudaGraphNode_t cmp_child;
  status = cudaGraphAddChildGraphNode(
      &cmp_child, cmp_branch_params.conditional.phGraph_out[0], nullptr, 0,
      compact);
  return static_cast<int64_t>(status);
#endif
}

namespace {

struct SamplerPrepareArgs {
  const uint4* hidden_src;
  uint4* hidden_dst;
  int hidden_u4;
  int n_hid_ctas;
  int64_t dense_addr;
  int64_t* dense_ptr_out;

  const int32_t* inputs_src;
  int32_t* inputs_dst;
  const int64_t* pos_src;
  int64_t* pos_dst;
  const int32_t* src_mapping;
  int32_t* dst_mapping;
  int32_t* expanded;

  const int64_t* ids_src;
  int64_t* ids_dst;
  const float* vals_src;
  float* vals_dst;
  int64_t src_sparse_stride;
  int64_t dst_sparse_stride;
  int sparse_size;
  int rows_per_req;

  const float* src_temp;
  float* dst_temp;
  const int32_t* src_topk;
  int32_t* dst_topk;
  const float* src_topp;
  float* dst_topp;
  const float* src_minp;
  float* dst_minp;
  const int64_t* src_seeds;
  int64_t* dst_seeds;
  int32_t* expanded_topk;
  float* expanded_topp;

  const float* src_rep;
  float* dst_rep;
  const float* src_freq;
  float* dst_freq;
  const float* src_pres;
  float* dst_pres;
  bool copy_params;
  bool copy_penalties;
};

__global__ void __launch_bounds__(128)
    sampler_graph_prepare_kernel(SamplerPrepareArgs a) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  if (bid < a.n_hid_ctas) {
    const int stride = a.n_hid_ctas * 128;
    for (int i = bid * 128 + tid; i < a.hidden_u4; i += stride) {
      a.hidden_dst[i] = __ldg(a.hidden_src + i);
    }
    if (bid == 0 && tid == 0) {
      a.dense_ptr_out[0] = a.dense_addr;
    }
    return;
  }

  const int index = bid - a.n_hid_ctas;
  const int32_t request = a.src_mapping[index];
  const int first = index * a.rows_per_req;
  const int64_t src_sp_off =
      static_cast<int64_t>(request) * a.src_sparse_stride;
  const int64_t dst_sp_off =
      static_cast<int64_t>(request) * a.dst_sparse_stride;
  for (int i = tid; i < a.sparse_size; i += 128) {
    a.ids_dst[dst_sp_off + i] = a.ids_src[src_sp_off + i];
    a.vals_dst[dst_sp_off + i] = a.vals_src[src_sp_off + i];
  }
  __shared__ int32_t s_topk;
  __shared__ float s_topp;
  if (tid < 32) {
    if (a.copy_params) {
      if (tid == 0) a.dst_temp[request] = a.src_temp[request];
      if (tid == 1) {
        const int32_t v = a.src_topk[request];
        a.dst_topk[request] = v;
        s_topk = v;
      }
      if (tid == 2) {
        const float v = a.src_topp[request];
        a.dst_topp[request] = v;
        s_topp = v;
      }
      if (tid == 3) a.dst_minp[request] = a.src_minp[request];
      if (tid == 4) a.dst_seeds[request] = a.src_seeds[request];
      if (a.copy_penalties) {
        if (tid == 5) a.dst_rep[request] = a.src_rep[request];
        if (tid == 6) a.dst_freq[request] = a.src_freq[request];
        if (tid == 7) a.dst_pres[request] = a.src_pres[request];
      }
    }
    if (tid == 0) {
      a.dst_mapping[index] = request;
    }
  }
  if (a.expanded_topk != nullptr) __syncthreads();
  if (tid < a.rows_per_req) {
    a.expanded[first + tid] = request;
    a.inputs_dst[first + tid] = a.inputs_src[first + tid];
    a.pos_dst[first + tid] = a.pos_src[first + tid];
    if (a.expanded_topk != nullptr) {
      a.expanded_topk[first + tid] = s_topk;
      a.expanded_topp[first + tid] = s_topp;
    }
  }
}

__global__ void __launch_bounds__(64)
    sampler_graph_copy_out_kernel(int64_t* __restrict__ dst_ids,
                                  int32_t* __restrict__ dst_cnt,
                                  const int64_t* __restrict__ src_ids,
                                  const int32_t* __restrict__ src_cnt,
                                  int n_ids, int n_cnt) {
  const int tid = threadIdx.x;
  for (int i = tid; i < n_ids; i += 64) {
    dst_ids[i] = src_ids[i];
  }
  if (tid < n_cnt) {
    dst_cnt[tid] = src_cnt[tid];
  }
}

}  // namespace

void sm70_sampler_graph_prepare_out(
    torch::Tensor hidden, torch::Tensor fixed_hidden,
    torch::Tensor dense_logits, torch::Tensor dense_pointer,
    torch::Tensor inputs, torch::Tensor fixed_inputs, torch::Tensor positions,
    torch::Tensor fixed_positions, torch::Tensor source_mapping,
    torch::Tensor mapping, torch::Tensor expanded, torch::Tensor ids,
    torch::Tensor fixed_ids, torch::Tensor values, torch::Tensor fixed_values,
    torch::Tensor src_temp, torch::Tensor dst_temp, torch::Tensor src_topk,
    torch::Tensor dst_topk, torch::Tensor src_topp, torch::Tensor dst_topp,
    torch::Tensor src_minp, torch::Tensor dst_minp, torch::Tensor src_seeds,
    torch::Tensor dst_seeds, std::optional<torch::Tensor> expanded_topk,
    std::optional<torch::Tensor> expanded_topp, torch::Tensor src_rep,
    torch::Tensor dst_rep, torch::Tensor src_freq, torch::Tensor dst_freq,
    torch::Tensor src_pres, torch::Tensor dst_pres, int64_t requests,
    int64_t rows_per_req, bool copy_params, bool copy_penalties) {
  const at::cuda::OptionalCUDAGuard guard(device_of(hidden));
  const int64_t hidden_bytes = hidden.numel() * hidden.element_size();
  TORCH_CHECK(hidden.is_contiguous() && fixed_hidden.is_contiguous() &&
                  (hidden_bytes % 16 == 0) &&
                  inputs.scalar_type() == torch::kInt32 &&
                  positions.scalar_type() == torch::kInt64 &&
                  ids.scalar_type() == torch::kInt64 &&
                  values.scalar_type() == torch::kFloat32,
              "sm70_sampler_graph_prepare_out: invalid tensor contract");
  SamplerPrepareArgs a{};
  a.hidden_src = reinterpret_cast<const uint4*>(hidden.data_ptr());
  a.hidden_dst = reinterpret_cast<uint4*>(fixed_hidden.data_ptr());
  a.hidden_u4 = static_cast<int>(hidden_bytes / 16);
  a.n_hid_ctas = (a.hidden_u4 + 127) / 128;
  if (a.n_hid_ctas > 32) a.n_hid_ctas = 32;
  if (a.n_hid_ctas < 1) a.n_hid_ctas = 1;
  a.dense_addr = reinterpret_cast<int64_t>(dense_logits.data_ptr());
  a.dense_ptr_out = dense_pointer.data_ptr<int64_t>();
  a.inputs_src = inputs.data_ptr<int32_t>();
  a.inputs_dst = fixed_inputs.data_ptr<int32_t>();
  a.pos_src = positions.data_ptr<int64_t>();
  a.pos_dst = fixed_positions.data_ptr<int64_t>();
  a.src_mapping = source_mapping.data_ptr<int32_t>();
  a.dst_mapping = mapping.data_ptr<int32_t>();
  a.expanded = expanded.data_ptr<int32_t>();
  a.ids_src = ids.data_ptr<int64_t>();
  a.ids_dst = fixed_ids.data_ptr<int64_t>();
  a.vals_src = values.data_ptr<float>();
  a.vals_dst = fixed_values.data_ptr<float>();
  a.src_sparse_stride = ids.stride(0);
  a.dst_sparse_stride = fixed_ids.stride(0);
  a.sparse_size = static_cast<int>(ids.size(1) * ids.size(2));
  a.rows_per_req = static_cast<int>(rows_per_req);
  a.src_temp = copy_params ? src_temp.data_ptr<float>() : nullptr;
  a.dst_temp = copy_params ? dst_temp.data_ptr<float>() : nullptr;
  a.src_topk = copy_params ? src_topk.data_ptr<int32_t>() : nullptr;
  a.dst_topk = copy_params ? dst_topk.data_ptr<int32_t>() : nullptr;
  a.src_topp = copy_params ? src_topp.data_ptr<float>() : nullptr;
  a.dst_topp = copy_params ? dst_topp.data_ptr<float>() : nullptr;
  a.src_minp = copy_params ? src_minp.data_ptr<float>() : nullptr;
  a.dst_minp = copy_params ? dst_minp.data_ptr<float>() : nullptr;
  a.src_seeds = copy_params ? src_seeds.data_ptr<int64_t>() : nullptr;
  a.dst_seeds = copy_params ? dst_seeds.data_ptr<int64_t>() : nullptr;
  a.expanded_topk = (copy_params && expanded_topk.has_value())
                        ? expanded_topk->data_ptr<int32_t>()
                        : nullptr;
  a.expanded_topp = (copy_params && expanded_topp.has_value())
                        ? expanded_topp->data_ptr<float>()
                        : nullptr;
  a.src_rep = copy_penalties ? src_rep.data_ptr<float>() : nullptr;
  a.dst_rep = copy_penalties ? dst_rep.data_ptr<float>() : nullptr;
  a.src_freq = copy_penalties ? src_freq.data_ptr<float>() : nullptr;
  a.dst_freq = copy_penalties ? dst_freq.data_ptr<float>() : nullptr;
  a.src_pres = copy_penalties ? src_pres.data_ptr<float>() : nullptr;
  a.dst_pres = copy_penalties ? dst_pres.data_ptr<float>() : nullptr;
  a.copy_params = copy_params;
  a.copy_penalties = copy_penalties;

  const int grid = a.n_hid_ctas + static_cast<int>(requests);
  sampler_graph_prepare_kernel<<<grid, 128, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_sampler_graph_copy_out(torch::Tensor dst_ids, torch::Tensor dst_cnt,
                                 torch::Tensor src_ids, torch::Tensor src_cnt) {
  const at::cuda::OptionalCUDAGuard guard(device_of(src_ids));
  sampler_graph_copy_out_kernel<<<1, 64, 0, at::cuda::getCurrentCUDAStream()>>>(
      dst_ids.data_ptr<int64_t>(), dst_cnt.data_ptr<int32_t>(),
      src_ids.data_ptr<int64_t>(), src_cnt.data_ptr<int32_t>(),
      static_cast<int>(src_ids.numel()), static_cast<int>(src_cnt.numel()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
