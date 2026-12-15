//===--- memory_pool_registry.hpp                                 --------===//
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===---------------------------------------------------------------------===//
///
/// \file
/// This file declares the registry of memory pools, one per SYCL context,
/// device and USM kind, and the accounting shared by all of them.
///
//===----------------------------------------------------------------------===//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <sycl/sycl.hpp>

#include "memory_pool.hpp"

namespace dpctl
{
namespace memory
{

class MemoryPoolRegistry
{
public:
    /*! @brief Returns the pool for the context, device and USM kind. Host
     * allocations share one pool per context.
     */
    static std::shared_ptr<MemoryPool> get_pool(const sycl::context &ctx,
                                                const sycl::device &dev,
                                                sycl::usm::alloc kind);

    /*! @brief Frees the blocks cached by all pools, and drops the pools left
     * with no USM allocation and no other owner.
     *
     * With `wait`, waits for the work on in-order queues that may still use
     * their cached blocks, which are otherwise freed by a later call.
     */
    static void empty_cache(bool wait) noexcept;

    /*! @brief The owner of the pooled block in use that contains `ptr`, among
     * the pools of `ctx`, or nullptr
     */
    static std::shared_ptr<void> owner_at(const sycl::context &ctx,
                                          const void *ptr) noexcept;

    /*! @brief Before `pool` allocates `nbytes` more, frees cached memory of
     * its device, oldest first across its pools, if they would then hold more
     * than the garbage collection threshold times the device memory. A
     * threshold not in (0, 1) disables this.
     */
    static void collect_garbage(MemoryPool &pool, std::size_t nbytes) noexcept;
    static double get_gc_threshold() noexcept;
    static void set_gc_threshold(double fraction) noexcept;

    /*! @brief Whether device allocations larger than the device memory fail
     * without waiting for queued work, as they cannot succeed. On by default.
     */
    static bool get_fail_fast() noexcept;
    static void set_fail_fast(bool fail_fast) noexcept;

    /*! @brief A count, shared by all pools, of blocks becoming free */
    static std::uint64_t next_free_age() noexcept;

    /*! @brief Number of pools */
    static std::size_t pool_count() noexcept;

    /*! @brief Empties the caches and stops caching for good */
    static void shutdown() noexcept;

    /*! @brief Total bytes the pools may cache. Zero disables caching. Only
     * USM allocations with no block in use can be freed to stay within it.
     */
    static std::size_t get_cache_limit() noexcept;
    /*! @brief Sets the cache limit, emptying the caches if they exceed it */
    static void set_cache_limit(std::size_t nbytes) noexcept;

    /*! @brief Size from which blocks of large allocations are not split,
     * nor used for smaller requests. The largest `std::size_t` means none.
     */
    static std::size_t get_max_split_size() noexcept;
    static void set_max_split_size(std::size_t nbytes) noexcept;

    /*! @brief An allocation that misses a pool's cache waits for released
     * blocks rather than allocate more while the bytes released while in use
     * exceed the larger of `floor` and the smaller of `ratio` times the bytes
     * in use and `headroom` times the device memory not in use or cached by
     * the pool. A negative ratio disables the limit, and a negative headroom
     * its device memory term. A floor of `SIZE_MAX` means the default of each
     * device, see `MemoryPool::pending_floor`.
     */
    static double get_pending_ratio() noexcept;
    static void set_pending_ratio(double ratio) noexcept;
    static std::size_t get_pending_floor() noexcept;
    static void set_pending_floor(std::size_t nbytes) noexcept;
    static double get_pending_headroom() noexcept;
    static void set_pending_headroom(double fraction) noexcept;

    /*! @brief The totals over all pools, including those dropped */
    static MemoryPoolStats total_stats() noexcept;

    /*! @brief The stats of the pool for the context, device and USM kind, if
     * there is one.
     */
    static bool pool_stats(const sycl::context &ctx,
                           const sycl::device &dev,
                           sycl::usm::alloc kind,
                           MemoryPoolStats &stats) noexcept;

    /*! @brief Sets the peaks of the totals and of all pools to the current
     * values
     */
    static void reset_peak_stats() noexcept;

    /*! @brief Whether the cached bytes exceed the limit */
    static bool cache_exceeded() noexcept;
    static void add_cached(std::size_t nbytes) noexcept;
    static void remove_cached(std::size_t nbytes) noexcept;
    static void add_used(std::size_t nbytes) noexcept;
    static void remove_used(std::size_t nbytes) noexcept;
    static void add_pending(std::size_t nbytes) noexcept;
    static void remove_pending(std::size_t nbytes) noexcept;
    static void add_reserved(std::size_t nbytes) noexcept;
    static void remove_reserved(std::size_t nbytes) noexcept;
    static void count_failed_allocation() noexcept;
};

} // namespace memory
} // namespace dpctl
