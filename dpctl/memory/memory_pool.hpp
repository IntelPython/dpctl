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
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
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
        // the in-order queue whose order covers the work that may use the
        // block, other than its recorded uses; only that queue reuses it
        std::optional<sycl::queue> owner{};
        // the barrier on its former owner while released after a fence
        std::optional<sycl::event> fence{};
        // other queues whose work may use the block, fenced when released
        std::vector<sycl::queue> queues{};
        // the owner of the block while it is in use
        std::weak_ptr<void> self{};
        // when the block became free, see MemoryPoolRegistry::next_free_age
        std::uint64_t freed_at = 0;
    };

    MemoryPool(const sycl::context &ctx,
               const sycl::device &dev,
               sycl::usm::alloc kind)
        : ctx_(ctx), dev_(dev), kind_(kind), device_memory_(device_memory(dev)),
          is_cpu_(is_cpu(dev))
    {
    }

    MemoryPool(const MemoryPool &) = delete;
    MemoryPool &operator=(const MemoryPool &) = delete;

    /*! @brief Returns a block of at least `nbytes` for work on `q`, or
     * nullptr if it could not be allocated.
     *
     * Device USM for an in-order `q` is owned by `q`: once released, it is
     * reused for `q` without waiting, as the queue orders the new work after
     * the old. With `may_wait`, an allocation that misses the cache first
     * waits for the oldest released blocks while the bytes released while in
     * use exceed the pending limit, see
     * `MemoryPoolRegistry::get_pending_ratio`. Expects the caller not to hold
     * the GIL if `may_wait`.
     */
    Block *
    allocate(std::size_t nbytes, const sycl::queue *q, bool may_wait) noexcept;

    /*! @brief Returns a block from `allocate` to the pool. It is reused once
     * the uses recorded for it have completed. No other work may be pending
     * on it.
     */
    void release(Block *block) noexcept;

    /*! @brief Records that the work behind `e` may use `block`, which must be
     * in use. Returns false if it could not be recorded.
     */
    bool record_use(Block *block, const sycl::event &e) noexcept;

    /*! @brief Records that work submitted to `q` before `block` is released
     * may use it, which must be in use. The release then submits a barrier
     * to `q`, and the block is not reused before it completes. Returns false
     * if it could not be recorded.
     */
    bool record_queue(Block *block, const sycl::queue &q) noexcept;

    /*! @brief Sets the owner of `block`, which must be in use, for `owner_at`
     */
    void set_self(Block *block, const std::shared_ptr<void> &owner) noexcept;

    /*! @brief The owner of the block in use that contains `ptr`, or nullptr */
    std::shared_ptr<void> owner_at(const void *ptr) noexcept;

    /*! @brief Whether `block`, which must be in use, is owned by `q` */
    bool owned_by(Block *block, const sycl::queue &q) noexcept;

    /*! @brief Frees the USM allocations that have no block in use or waiting
     * for its uses to complete.
     *
     * Free blocks owned by a queue are first fenced with a barrier on it. With
     * `wait`, the barriers of all fenced blocks are waited for and the blocks
     * freed; otherwise they are freed by a later call once the barriers
     * complete.
     */
    void empty_cache(bool wait) noexcept;

    /*! @brief Like `allocate`, but first waits for the uses of blocks
     * released while in use to complete, oldest first and a growing number
     * at a time, emptying the cache and trying again after each wait. Returns
     * nullptr once there is nothing left to wait for, or at once if
     * `fails_fast`. Expects the caller not to hold the GIL.
     */
    Block *allocate_after_released(std::size_t nbytes,
                                   const sycl::queue *q) noexcept;

    /*! @brief Makes the released blocks whose uses have completed free,
     * oldest first, stopping at the first still in use
     */
    void reuse_completed() noexcept;

    /*! @brief Appends the free age of each whole cached USM allocation, see
     * `MemoryPoolRegistry::next_free_age`, and the bytes `release_cached`
     * would free: its size, or 0 if it is owned by a queue
     */
    void cached_ages(std::vector<std::pair<std::uint64_t, std::size_t>> &ages);

    /*! @brief Frees the whole cached USM allocations with a free age of at
     * most `max_age`. Those owned by a queue are fenced instead, and freed by
     * a later call.
     */
    void release_cached(std::uint64_t max_age) noexcept;

    /*! @brief Bytes in the USM allocations the pool holds */
    std::size_t reserved_bytes() noexcept;

    const sycl::device &device() const noexcept { return dev_; }
    sycl::usm::alloc kind() const noexcept { return kind_; }
    std::size_t device_memory() const noexcept { return device_memory_; }

    /*! @brief Whether allocating `nbytes` fails without waiting for queued
     * work, see `MemoryPoolRegistry::get_fail_fast`
     */
    bool fails_fast(std::size_t nbytes) const noexcept;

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
    struct FreeLists
    {
        FreeBlocks small;
        FreeBlocks large;

        FreeBlocks &of(bool is_small) { return is_small ? small : large; }
        const FreeBlocks &of(bool is_small) const
        {
            return is_small ? small : large;
        }
        bool empty() const { return small.empty() && large.empty(); }
    };
    struct OwnedFreeLists
    {
        sycl::queue owner;
        FreeLists lists;
    };

    sycl::context ctx_;
    sycl::device dev_;
    sycl::usm::alloc kind_;
    // global memory of the device, or 0 if unknown
    std::size_t device_memory_;
    bool is_cpu_;

    static bool is_cpu(const sycl::device &dev) noexcept
    {
        try {
            return dev.is_cpu();
        } catch (...) {
            return false;
        }
    }

    /*! @brief The pending floor set, or else the default for the device */
    std::size_t pending_floor() const noexcept;

    static std::size_t device_memory(const sycl::device &dev) noexcept
    {
        try {
            return dev.get_info<sycl::info::device::global_mem_size>();
        } catch (...) {
            return 0;
        }
    }

    std::mutex mutex_;
    // free blocks owned by no queue
    FreeLists free_;
    // free blocks of each owning queue, dropped once empty
    std::list<OwnedFreeLists> owned_free_;
    // released blocks waiting for their uses to complete, oldest first
    std::vector<Block *> released_;
    // the first block of each USM allocation, by its address
    std::map<const char *, Block *> allocations_;
    MemoryPoolStats stats_;

    std::optional<sycl::queue> owner_for(const sycl::queue *q) const noexcept;
    FreeLists *find_lists(const std::optional<sycl::queue> &owner);
    FreeLists &lists(const std::optional<sycl::queue> &owner);
    void erase_free(Block *block);
    void insert_free(Block *block);
    void drop_empty_owned_lists();
    Block *take_free(std::size_t size,
                     bool small,
                     const std::optional<sycl::queue> &owner);
    bool fits(const Block *block, std::size_t size, bool small) const;
    void uses_over_pending_limit(std::vector<sycl::event> &uses);
    void fence_other_owners(std::size_t size,
                            bool small,
                            const std::optional<sycl::queue> &owner);
    bool fence(const sycl::queue &owner, std::vector<Block *> &blocks);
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

    bool owned_by(const sycl::queue &q) const noexcept
    {
        return pool_->owned_by(block_, q);
    }

    bool record_queue(const sycl::queue &q) const noexcept
    {
        return pool_->record_queue(block_, q);
    }

private:
    std::shared_ptr<MemoryPool> pool_;
    MemoryPool::Block *block_;
};

} // namespace memory
} // namespace dpctl
