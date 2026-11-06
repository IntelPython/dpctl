//===--- memory_pool.hpp                                     -------------===//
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
/// This file declares a cache of USM allocations for one SYCL context, device
/// and USM kind.
///
//===----------------------------------------------------------------------===//

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <sycl/sycl.hpp>
#include <utility>
#include <vector>

namespace dpctl
{
namespace memory
{

/*! @brief Blocks start at multiples of this from the start of their USM
 * allocation
 */
constexpr std::size_t block_granularity = 512;

/*! @brief Bytes and counts of a pool, or of all pools */
struct MemoryPoolStats
{
    // bytes in blocks in use
    std::size_t used_bytes = 0;
    // bytes in blocks released while work may still use them
    std::size_t pending_bytes = 0;
    // bytes in free blocks
    std::size_t cached_bytes = 0;
    // bytes in the USM allocations made and not freed
    std::size_t reserved_bytes = 0;
    std::size_t peak_used_bytes = 0;
    std::size_t peak_reserved_bytes = 0;
    std::size_t free_blocks = 0;
    // USM allocations made, freed, and that failed
    std::size_t allocations = 0;
    std::size_t frees = 0;
    std::size_t failed_allocations = 0;
};

class MemoryPool
{
public:
    /*! @brief A part of a USM allocation made by the pool */
    struct Block
    {
        char *ptr;
        std::size_t size;
        bool free;
        bool small;
        // neighbours within the same USM allocation
        Block *prev;
        Block *next;
        // events of work that may use the block
        std::vector<sycl::event> uses{};
        std::size_t prune_at = 8;
    };

    MemoryPool(const sycl::context &ctx,
               const sycl::device &dev,
               sycl::usm::alloc kind)
        : ctx_(ctx), dev_(dev), kind_(kind)
    {
    }

    MemoryPool(const MemoryPool &) = delete;
    MemoryPool &operator=(const MemoryPool &) = delete;

    /*! @brief Returns a block of at least `nbytes`, or nullptr if it could
     * not be allocated.
     */
    Block *allocate(std::size_t nbytes) noexcept;

    /*! @brief Returns a block from `allocate` to the pool. It is reused once
     * the uses recorded for it have completed. No other work may be pending
     * on it.
     */
    void release(Block *block) noexcept;

    /*! @brief Records that the work behind `e` may use `block`, which must be
     * in use. Returns false if it could not be recorded.
     */
    bool record_use(Block *block, const sycl::event &e) noexcept;

    /*! @brief Frees the USM allocations that have no block in use or waiting
     * for its uses to complete
     */
    void empty_cache() noexcept;

    /*! @brief Like `allocate`, but first waits for the uses of blocks
     * released while in use to complete, oldest first and a growing number
     * at a time, emptying the cache and trying again after each wait. Returns
     * nullptr once there is nothing left to wait for. Expects the caller not
     * to hold the GIL.
     */
    Block *allocate_after_released(std::size_t nbytes) noexcept;

    /*! @brief Whether the pool holds no USM allocation */
    bool unused() noexcept;

    MemoryPoolStats stats() noexcept;

    /*! @brief Sets the peaks to the current values */
    void reset_peak_stats() noexcept;

private:
    struct BlockLess
    {
        bool operator()(const Block *a, const Block *b) const
        {
            if (a->size != b->size) {
                return a->size < b->size;
            }
            return std::less<char *>()(a->ptr, b->ptr);
        }
    };
    using FreeBlocks = std::set<Block *, BlockLess>;

    sycl::context ctx_;
    sycl::device dev_;
    sycl::usm::alloc kind_;

    std::mutex mutex_;
    FreeBlocks free_small_;
    FreeBlocks free_large_;
    // released blocks waiting for their uses to complete, oldest first
    std::vector<Block *> released_;
    MemoryPoolStats stats_;

    FreeBlocks &free_blocks(bool small)
    {
        return small ? free_small_ : free_large_;
    }
    Block *take_free(std::size_t size, bool small);
    void split(Block *block, std::size_t size);
    void *make_free(Block *block);
    // update stats_ and the totals, expecting mutex_ to be held
    void add_used(std::size_t nbytes);
    void remove_used(std::size_t nbytes);
    void add_pending(std::size_t nbytes);
    void remove_pending(std::size_t nbytes);
    void add_cached(std::size_t nbytes);
    void remove_cached(std::size_t nbytes);
    void add_reserved(std::size_t nbytes);
    void remove_reserved(std::size_t nbytes);
    void reuse_released(bool all, std::vector<void *> &to_free);
    char *sycl_malloc(std::size_t nbytes) noexcept;
    void sycl_free(void *ptr) noexcept;
};

class USMPoolDeleter
{
public:
    USMPoolDeleter(std::shared_ptr<MemoryPool> pool, MemoryPool::Block *block)
        : pool_(std::move(pool)), block_(block)
    {
    }

    void operator()(void *) const noexcept { pool_->release(block_); }

    bool record_use(const sycl::event &e) const noexcept
    {
        return pool_->record_use(block_, e);
    }

private:
    std::shared_ptr<MemoryPool> pool_;
    MemoryPool::Block *block_;
};

} // namespace memory
} // namespace dpctl
