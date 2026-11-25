#pragma once
#include "cutlass_recipe.cuh"

// Pipeline initialization adapted from pinned CUTLASS mma_multistage.h.
// Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

namespace tnn::hip::iris::gemm::nvidia {

// Consumer owns its private checkpoint state. Scratch aliases the pipeline
// only after its asynchronous copies are fully drained in finish().
template<class Recipe, class Consumer>
struct CutlassConsumerMma : Recipe::Mma {
    using Parent = typename Recipe::Mma;
    using FragmentC = typename Parent::FragmentC;
    using IteratorA = typename Parent::IteratorA;
    using IteratorB = typename Parent::IteratorB;
    using SharedStorage = typename Parent::SharedStorage;
    unsigned* scratch;

    CUTLASS_DEVICE
    CutlassConsumerMma(SharedStorage& storage, int thread, int warp, int lane)
        : Parent(storage, thread, warp, lane),
          scratch(reinterpret_cast<unsigned*>(&storage)) {
        static_assert(sizeof(SharedStorage) >= Consumer::scratch_words * sizeof(unsigned));
    }

    CUTLASS_DEVICE void operator()(int remaining, FragmentC& accum,
        IteratorA a, IteratorB b, FragmentC const& source) {
        static_assert(!Parent::Detail::kStagedAccumulation);
        this->prologue(a, b, remaining);
        this->gmem_wait();
        accum = source;
        typename Parent::PublicPipeState pipeline;
        a.clear_mask(remaining == 0);
        b.clear_mask(remaining == 0);
        this->warp_tile_iterator_A_.set_kgroup_index(0);
        this->warp_tile_iterator_A_.load(pipeline.warp_loaded_frag_A_[0]);
        ++this->warp_tile_iterator_A_;
        this->warp_tile_iterator_B_.set_kgroup_index(0);
        this->warp_tile_iterator_B_.load(pipeline.warp_loaded_frag_B_[0]);
        ++this->warp_tile_iterator_B_;
        typename Parent::Operator transform;
        transform.transform(pipeline.warp_transformed_frag_A_[0], pipeline.warp_transformed_frag_B_[0],
                            pipeline.warp_loaded_frag_A_[0], pipeline.warp_loaded_frag_B_[0]);
        Consumer consumer(scratch);
        int completed_k = 0;

        CUTLASS_GEMM_LOOP
        for (; remaining > (-Parent::kStages + 1);) {
            this->mac_loop_iter(pipeline, accum, a, b, remaining);
            completed_k += 64;
            if (completed_k % Consumer::checkpoint_k == 0) consumer(accum, completed_k);
        }

        cutlass::arch::cp_async_fence();
        cutlass::arch::cp_async_wait<0>();
        __syncthreads();
        consumer.finish();
    }


};

// Suppresses full-D stores; the consumer defines the observable output.
template<class Recipe>
struct CutlassNoStore : Recipe::Gemm::GemmKernel::Epilogue {
    using Parent = typename Recipe::Gemm::GemmKernel::Epilogue;
    using Parent::Parent;
    template<class... Args>
    CUTLASS_DEVICE void operator()(Args&&...) {}
};

} // namespace tnn::hip::iris::gemm::nvidia
