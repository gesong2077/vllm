#include "core/registration.h"
#include "rocm/ops.h"

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, rocm_ops) {
  // vLLM custom ops for rocm

  // Custom gemm op for matrix-vector multiplication
  rocm_ops.def(
      "LLMM1(Tensor in_a, Tensor in_b, int rows_per_block) -> "
      "Tensor");
  rocm_ops.impl("LLMM1", torch::kCUDA, &LLMM1);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitK", torch::kCUDA, &wvSplitK);

  // Exact gfx1201 decode kernel for the BF16 Laguna shared expert.  It
  // computes silu(hidden @ gate.T) * (hidden @ up.T) in one launch and keeps
  // the activation row in LDS across both projections.
  rocm_ops.def(
      "gfx1201_bf16_silu_mul_gemv(Tensor gate_weight, Tensor up_weight, "
      "Tensor hidden) -> Tensor");
  rocm_ops.impl("gfx1201_bf16_silu_mul_gemv", torch::kCUDA,
                &gfx1201Bf16SiluMulGemv);

  // Exact Laguna-S TP4 decode fusion.  The per-head attention gate has only
  // 12 local rows, so fold it into the 2048-row QKV launch and reuse the
  // normalized hidden state already resident in LDS.
  rocm_ops.def(
      "gfx1201_laguna_qkv_gate_gemv(Tensor qkv_weight, Tensor gate_weight, "
      "Tensor hidden, Tensor! qkv_output, Tensor! gate_output) -> ()");
  rocm_ops.impl("gfx1201_laguna_qkv_gate_gemv", torch::kCUDA,
                &gfx1201LagunaQkvGateGemv);

  // W4A16 grouped skinny GEMM: packed int4 weights, per-group scales,
  // optional zero points for asymmetric quantization
  rocm_ops.def(
      "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_zero_points, Tensor? in_bias, int CuCount, "
      "int group_size) -> Tensor");
  rocm_ops.impl("wvSplitK_int4_g", torch::kCUDA, &wvSplitK_int4_g);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitKrc(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitKrc", torch::kCUDA, &wvSplitKrc);

  // wvSplitK for fp8
  rocm_ops.def(
      "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor? in_bias, Tensor! out_c, "
      "Tensor scale_a, "
      "          Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQ", torch::kCUDA, &wvSplitKQ);

  // wvSplitK for 128x128 block-scaled fp8
  rocm_ops.def(
      "wvSplitKQBlock(Tensor in_a, Tensor in_b, Tensor? in_bias, "
      "Tensor! out_c, Tensor scale_a, Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQBlock", torch::kCUDA, &wvSplitKQBlock);

  // gfx12 small-M per-token/per-channel FP8 GEMM consuming AITER's one-time
  // 16x16 preshuffled weight layout.  This keeps decode and prefill on one
  // physical weight without a multi-gigabyte duplicate checkpoint copy.
  rocm_ops.def(
      "wvSplitKQPreShuffledPTPC(Tensor in_a, Tensor in_b, Tensor? in_bias, "
      "Tensor! out_c, Tensor scale_a, Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQPreShuffledPTPC", torch::kCUDA,
                &wvSplitKQPreShuffledPTPC);

  // gfx12 small-M per-token/per-channel FP8 GEMM for the ordinary row-major
  // [N,K] weight layout.  This complements the preshuffled operator so mixed
  // FP8 checkpoints do not have to duplicate or rewrite channel-wise weights.
  rocm_ops.def(
      "wvSplitKQRowMajorPTPC(Tensor in_a, Tensor in_b, Tensor? in_bias, "
      "Tensor! out_c, Tensor scale_a, Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQRowMajorPTPC", torch::kCUDA,
                &wvSplitKQRowMajorPTPC);

  // Exact gfx1201 Qwen3.5/3.6-27B TP2 M=1 GDN input projections. This is a
  // separate opt-in ABI; the generic skinny GEMM operators are unchanged.
  rocm_ops.def(
      "gfx1201_gdn_dual_projection(Tensor q_weight, Tensor q_activation, "
      "Tensor q_activation_scale, Tensor q_weight_scale, Tensor hidden, "
      "Tensor ba_weight, Tensor! q_output, Tensor! ba_output) -> ()");
  rocm_ops.impl("gfx1201_gdn_dual_projection", torch::kCUDA,
                &gfx1201GdnDualProjection);

#ifdef VLLM_ROCM_GFX1100
  // W4A16 GPTQ kernels for AMD RDNA3 (gfx1100).
  rocm_ops.def(
      "gptq_gemm_rdna3(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, Tensor b_g_idx, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3", torch::kCUDA, &gptq_gemm_rdna3);

  rocm_ops.def(
      "gptq_gemm_rdna3_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, Tensor b_g_idx, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3_wmma", torch::kCUDA, &gptq_gemm_rdna3_wmma);

#endif

#ifdef VLLM_ROCM_RDNA_W4A16
  // Fused routed W4A16 kernel shared by RDNA3 and RDNA4. Keep the existing
  // operator name for ABI compatibility with the RDNA3 implementation.
  rocm_ops.def(
      "moe_gptq_gemm_rdna3(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_gptq_gemm_rdna3", torch::kCUDA, &moe_gptq_gemm_rdna3);
#endif

#ifdef VLLM_ROCM_GFX12X
  // Refine approximate FP8 lm_head logits with exact BF16/FP16 candidate dots.
  rocm_ops.def(
      "fp8_lm_head_refine(Tensor local_logits, Tensor hidden, Tensor weight, "
      "Tensor! candidate_indices, Tensor! candidate_logits, "
      "Tensor! out_values, Tensor! out_indices, int partitions) -> ()");
  rocm_ops.impl("fp8_lm_head_refine", torch::kCUDA, &fp8_lm_head_refine);

  // W4A16 GPTQ dense kernel for AMD RDNA4 (gfx12xx).
  rocm_ops.def(
      "gptq_gemm_rdna4(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, Tensor b_g_idx, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna4", torch::kCUDA, &gptq_gemm_rdna4);

  rocm_ops.def(
      "gptq_gemm_rdna4_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, Tensor b_g_idx, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna4_wmma", torch::kCUDA, &gptq_gemm_rdna4_wmma);

  rocm_ops.def(
      "awq_gemm_rdna4(Tensor a, Tensor qweight, Tensor scales, Tensor qzeros) "
      "-> Tensor");
  rocm_ops.impl("awq_gemm_rdna4", torch::kCUDA, &awq_gemm_rdna4);

  rocm_ops.def("awq_to_gptq_rdna4(Tensor packed, bool is_qweight) -> Tensor");
  rocm_ops.impl("awq_to_gptq_rdna4", torch::kCUDA, &awq_to_gptq_rdna4);
#endif

  // Custom attention op
  // Compute the attention between an input query and the cached
  // keys/values using PagedAttention.
  rocm_ops.def(
      "paged_attention(Tensor! out, Tensor exp_sums,"
      "                Tensor max_logits, Tensor tmp_out,"
      "                Tensor query, Tensor key_cache,"
      "                Tensor value_cache, int num_kv_heads,"
      "                float scale, Tensor block_tables,"
      "                Tensor seq_lens,"
      "                Tensor? query_start_loc,"
      "                int block_size,"
      "                int max_seq_len,"
      "                Tensor? alibi_slopes,"
      "                str kv_cache_dtype,"
      "                Tensor k_scale, Tensor v_scale,"
      "                Tensor? fp8_out_scale,"
      "                str mfma_type) -> ()");
  rocm_ops.impl("paged_attention", torch::kCUDA, &paged_attention);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
