// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/all.h>
#include <torch/library.h>

#include <optional>

int64_t sm70_sampler_graph_attach_branch(torch::Tensor flags,
                                         int64_t parent_handle,
                                         int64_t reference_handle,
                                         int64_t compact_handle,
                                         std::optional<torch::Tensor> counters);
int64_t sm70_sampler_graph_prepare_collective(torch::Tensor flags,
                                              int64_t graph_handle);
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
    int64_t rows_per_req, bool copy_params, bool copy_penalties);
void sm70_sampler_graph_copy_out(torch::Tensor dst_ids, torch::Tensor dst_cnt,
                                 torch::Tensor src_ids, torch::Tensor src_cnt);

void sm70_sample_sorted_top20_philox_out(
    torch::Tensor sampled_token_out, torch::Tensor sparse_ids_out,
    torch::Tensor sparse_probs_out, torch::Tensor top_values,
    torch::Tensor top_indices, const std::optional<at::Generator>& generator,
    int64_t vocab_size, double top_p);

void sm70_sample_sorted_top20_philox_token_out(
    torch::Tensor sampled_token_out, torch::Tensor top_values,
    torch::Tensor top_indices, const std::optional<at::Generator>& generator,
    int64_t vocab_size, double top_p);

void sm70_sample_chunked_top20_philox_token_out(
    torch::Tensor sampled_token_out, torch::Tensor global_values,
    torch::Tensor local_indices, torch::Tensor global_positions,
    const std::optional<at::Generator>& generator, int64_t vocab_size,
    double top_p, int64_t chunk_size);

// Keep these registrations in a wheel-safe sidecar. Adding the sampler must
// not relink or perturb the speed- and quality-frozen primary vllm._C module;
// Python loads this fragment only for the explicitly admitted SM70 route.
TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "sm70_sampler_graph_attach_branch(Tensor flags, int parent_handle, "
      "int reference_handle, int compact_handle, Tensor? counters=None) -> "
      "int");
  ops.impl("sm70_sampler_graph_attach_branch", torch::kCUDA,
           &sm70_sampler_graph_attach_branch);
  ops.def(
      "sm70_sampler_graph_prepare_collective(Tensor flags, int graph_handle) "
      "-> int");
  ops.impl("sm70_sampler_graph_prepare_collective", torch::kCUDA,
           &sm70_sampler_graph_prepare_collective);
  ops.def(
      "sm70_sampler_graph_prepare_out(Tensor hidden, Tensor(a!) fixed_hidden, "
      "Tensor dense_logits, Tensor(b!) dense_pointer, Tensor inputs, "
      "Tensor(c!) fixed_inputs, Tensor positions, Tensor(d!) fixed_positions, "
      "Tensor source_mapping, Tensor(e!) mapping, Tensor(f!) expanded, "
      "Tensor ids, Tensor(g!) fixed_ids, Tensor values, "
      "Tensor(h!) fixed_values, Tensor src_temp, Tensor(i!) dst_temp, "
      "Tensor src_topk, Tensor(j!) dst_topk, Tensor src_topp, "
      "Tensor(k!) dst_topp, Tensor src_minp, Tensor(l!) dst_minp, "
      "Tensor src_seeds, Tensor(m!) dst_seeds, Tensor? expanded_topk, "
      "Tensor? expanded_topp, Tensor src_rep, Tensor(n!) dst_rep, "
      "Tensor src_freq, Tensor(o!) dst_freq, Tensor src_pres, "
      "Tensor(p!) dst_pres, int requests, int rows_per_req, "
      "bool copy_params, bool copy_penalties) -> ()");
  ops.impl("sm70_sampler_graph_prepare_out", torch::kCUDA,
           &sm70_sampler_graph_prepare_out);
  ops.def(
      "sm70_sampler_graph_copy_out(Tensor(a!) dst_ids, Tensor(b!) dst_cnt, "
      "Tensor src_ids, Tensor src_cnt) -> ()");
  ops.impl("sm70_sampler_graph_copy_out", torch::kCUDA,
           &sm70_sampler_graph_copy_out);

  ops.def(
      "sm70_sample_sorted_top20_philox_out(Tensor(a!) sampled_token_out, "
      "Tensor(b!) sparse_ids_out, Tensor(c!) sparse_probs_out, "
      "Tensor top_values, Tensor top_indices, Generator? generator, "
      "int vocab_size, float top_p) -> ()");
  ops.impl("sm70_sample_sorted_top20_philox_out", torch::kCUDA,
           &sm70_sample_sorted_top20_philox_out);

  ops.def(
      "sm70_sample_sorted_top20_philox_token_out(Tensor(a!) "
      "sampled_token_out, Tensor top_values, Tensor top_indices, "
      "Generator? generator, int vocab_size, float top_p) -> ()");
  ops.impl("sm70_sample_sorted_top20_philox_token_out", torch::kCUDA,
           &sm70_sample_sorted_top20_philox_token_out);

  ops.def(
      "sm70_sample_chunked_top20_philox_token_out(Tensor(a!) "
      "sampled_token_out, Tensor global_values, Tensor local_indices, "
      "Tensor global_positions, Generator? generator, int vocab_size, "
      "float top_p, int chunk_size) -> ()");
  ops.impl("sm70_sample_chunked_top20_philox_token_out", torch::kCUDA,
           &sm70_sample_chunked_top20_philox_token_out);
}
