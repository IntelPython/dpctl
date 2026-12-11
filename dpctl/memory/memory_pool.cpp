//===--- memory_pool.cpp                                     -------------===//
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
/// This file implements a cache of USM allocations for one SYCL context,
/// device and USM kind.
///
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <utility>
#include <vector>

#include "memory_pool.hpp"
#include "memory_pool_registry.hpp"
#include "syclinterface/dpctl_sycl_event_interface.h"
#include "syclinterface/dpctl_sycl_queue_interface.h"
#include "syclinterface/dpctl_sycl_type_casters.hpp"

namespace dpctl
{
namespace memory
{

namespace
{

// requests up to this size come from small allocations, and blocks of large
// allocations are only split if more than this would be left over
constexpr std::size_t small_block_limit = std::size_t(1) << 20;
constexpr std::size_t small_allocation_size = std::size_t(2) << 20;
// larger requests below this share allocations of mid_allocation_size
constexpr std::size_t mid_block_limit = std::size_t(10) << 20;
constexpr std::size_t mid_allocation_size = std::size_t(20) << 20;
// other large allocations are rounded up to this, so that blocks of nearby
// sizes can be reused for each other
constexpr std::size_t large_allocation_step = std::size_t(2) << 20;

std::size_t round_up(std::size_t n, std::size_t step)
{
    const std::size_t rem = n % step;
    if (rem == 0) {
        return n;
    }
    if (n > std::numeric_limits<std::size_t>::max() - (step - rem)) {
        return 0;
    }
    return n + (step - rem);
}

// the size of the USM allocation that serves a request of `size`
std::size_t allocation_size(std::size_t size, bool small) noexcept
{
    if (small) {
        return small_allocation_size;
    }
    // blocks of at least the maximal split size are never split
    if (size < mid_block_limit &&
        mid_allocation_size < MemoryPoolRegistry::get_max_split_size())
    {
        return mid_allocation_size;
    }
    return round_up(size, large_allocation_step);
}

bool is_complete(const sycl::event &e) noexcept
{
    try {
        return e.get_info<sycl::info::event::command_execution_status>() ==
               sycl::info::event_command_status::complete;
    } catch (...) {
        // no evidence that the work is done with the block
        return false;
    }
}

void drop_completed(std::vector<sycl::event> &uses) noexcept
{
    uses.erase(std::remove_if(uses.begin(), uses.end(), is_complete),
               uses.end());
}

// an event that completes once the work submitted to `q` so far has, through
// libsyclinterface, which implements it for each SYCL implementation; throws
// if it could not be submitted
sycl::event submit_barrier(const sycl::queue &q)
{
    using dpctl::syclinterface::unwrap;
    using dpctl::syclinterface::wrap;

    DPCTLSyclEventRef ERef = DPCTLQueue_SubmitBarrier(wrap<sycl::queue>(&q));
    if (!ERef) {
        throw std::runtime_error("Could not submit a barrier");
    }
    sycl::event e = *unwrap<sycl::event>(ERef);
    DPCTLEvent_Delete(ERef);
    return e;
}

// whether two free neighbours can be merged: unowned blocks have no pending
// work, so they can join an owned one, which the result then belongs to
bool same_owner_or_none(const MemoryPool::Block *a,
                        const MemoryPool::Block *b) noexcept
{
    return !a->owner || !b->owner || *a->owner == *b->owner;
}

// drops the uses that have completed from the oldest, stopping at the first
// that has not, so that recent ones are not queried: querying an event the
// runtime has not submitted yet makes it submit its open batch of commands
void drop_completed_prefix(std::vector<sycl::event> &uses) noexcept
{
    auto first_running =
        std::find_if_not(uses.begin(), uses.end(), is_complete);
    uses.erase(uses.begin(), first_running);
}

// frees `ptr` now if it cannot be added to `to_free`
void add_to_free(std::vector<void *> &to_free,
                 void *ptr,
                 const sycl::context &ctx) noexcept
{
    try {
        to_free.push_back(ptr);
    } catch (...) {
        try {
            sycl::free(ptr, ctx);
        } catch (...) {
        }
    }
}

} // namespace

MemoryPool::Block *MemoryPool::allocate(std::size_t nbytes,
                                        const sycl::queue *q,
                                        bool may_wait) noexcept
{
    const std::size_t size = round_up(nbytes, block_granularity);
    if (size == 0) {
        return nullptr;
    }
    const bool small = size <= small_block_limit;
    std::optional<sycl::queue> owner = owner_for(q);
    // not worth waiting for released blocks if it can never succeed
    const bool limit_pending = may_wait && !fails_fast(size);

    Block *block = nullptr;
    for (bool waited = false;; waited = true) {
        std::vector<void *> to_free;
        std::vector<sycl::event> uses;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            block = take_free(size, small, owner);
            if (!block && !released_.empty()) {
                // oldest first, as Torch does, so that recent uses the
                // runtime may not have submitted yet are not queried
                reuse_released(false, to_free);
                block = take_free(size, small, owner);
            }
            if (block) {
                split(block, size);
                block->owner = owner;
                add_used(block->size);
            }
            else if (limit_pending && !waited) {
                uses_over_pending_limit(uses);
            }
            if (!block && uses.empty()) {
                // so that a later allocation can use them
                fence_other_owners(size, small, owner);
            }
        }
        for (void *ptr : to_free) {
            sycl_free(ptr);
        }
        if (block) {
            return block;
        }
        if (uses.empty()) {
            break;
        }
        for (sycl::event &e : uses) {
            try {
                e.wait();
            } catch (...) {
                // the block stays released until the event reports complete
            }
        }
    }

    std::size_t alloc_size = allocation_size(size, small);
    char *ptr = nullptr;
    // zero if rounding up overflowed
    if (alloc_size != 0) {
        // frees cached memory of the device first if it holds too much
        MemoryPoolRegistry::collect_garbage(*this, alloc_size);
        ptr = sycl_malloc(alloc_size);
    }
    if (!ptr && alloc_size != size) {
        // rounding up may exceed the maximal allocation size
        alloc_size = size;
        ptr = sycl_malloc(alloc_size);
    }
    if (ptr) {
        block = new (std::nothrow)
            Block{ptr, alloc_size, false, small, nullptr, nullptr};
        if (!block) {
            sycl_free(ptr);
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (block) {
        try {
            allocations_.emplace(block->ptr, block);
        } catch (...) {
            sycl_free(block->ptr);
            delete block;
            block = nullptr;
        }
    }
    if (!block) {
        ++stats_.failed_allocations;
        MemoryPoolRegistry::count_failed_allocation();
        return nullptr;
    }
    add_reserved(alloc_size);
    split(block, size);
    block->owner = std::move(owner);
    add_used(block->size);
    return block;
}

void MemoryPool::release(Block *block) noexcept
{
    // nothing else refers to `block` now, so its queues need no lock
    bool fenced = true;
    try {
        for (sycl::queue &q : block->queues) {
            block->uses.push_back(submit_barrier(q));
        }
        block->queues.clear();
    } catch (...) {
        fenced = false;
    }

    std::vector<void *> to_free;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        remove_used(block->size);
        block->self.reset();
        if (!fenced) {
            // leaked, as work on a recorded queue may still use it
            return;
        }

        // not queried here: the uses are typically just submitted, and
        // querying them makes the runtime submit its open batch of commands
        if (block->uses.empty()) {
            if (void *ptr = make_free(block)) {
                add_to_free(to_free, ptr, ctx_);
            }
        }
        else {
            try {
                released_.push_back(block);
                add_pending(block->size);
            } catch (...) {
                // leaked, as its uses may not have completed
            }
        }
    }
    for (void *ptr : to_free) {
        sycl_free(ptr);
    }
}

bool MemoryPool::record_use(Block *block, const sycl::event &e) noexcept
{
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<sycl::event> &uses = block->uses;
        if (uses.size() >= block->prune_at) {
            drop_completed_prefix(uses);
            block->prune_at = std::max<std::size_t>(8, 2 * uses.size());
        }
        uses.push_back(e);
        return true;
    } catch (...) {
        return false;
    }
}

bool MemoryPool::fails_fast(std::size_t nbytes) const noexcept
{
    return kind_ == sycl::usm::alloc::device && device_memory_ > 0 &&
           nbytes > device_memory_ && MemoryPoolRegistry::get_fail_fast();
}

std::size_t MemoryPool::pending_floor() const noexcept
{
    const std::size_t floor = MemoryPoolRegistry::get_pending_floor();
    if (floor != std::numeric_limits<std::size_t>::max()) {
        return floor;
    }
    // CPU devices measured faster with a lower floor
    return is_cpu_ ? std::size_t(128) << 20 : std::size_t(512) << 20;
}

// expects mutex_ to be held; copies into `uses` those of the oldest released
// blocks, as many as bring the bytes released while in use back within the
// pending limit, if it is exceeded
void MemoryPool::uses_over_pending_limit(std::vector<sycl::event> &uses)
{
    const double ratio = MemoryPoolRegistry::get_pending_ratio();
    if (ratio < 0) {
        return;
    }
    double allowance = ratio * static_cast<double>(stats_.used_bytes);
    const double headroom = MemoryPoolRegistry::get_pending_headroom();
    if (headroom >= 0 && device_memory_ > 0) {
        // leaves the rest of the device memory not in use or cached by the
        // pool to allocations outside it
        const double held =
            static_cast<double>(stats_.used_bytes + stats_.cached_bytes);
        const double left = static_cast<double>(device_memory_) - held;
        allowance = std::min(allowance, headroom * std::max(left, 0.0));
    }
    const double limit =
        std::max(static_cast<double>(pending_floor()), allowance);
    const double pending = static_cast<double>(stats_.pending_bytes);
    if (pending <= limit) {
        return;
    }
    double covered = 0;
    try {
        for (const Block *block : released_) {
            if (pending - covered <= limit) {
                break;
            }
            uses.insert(uses.end(), block->uses.begin(), block->uses.end());
            covered += static_cast<double>(block->size);
        }
    } catch (...) {
        // waits for those copied so far
    }
}

bool MemoryPool::record_queue(Block *block, const sycl::queue &q) noexcept
{
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (block->owner && *block->owner == q) {
            // its order already covers the work
            return true;
        }
        for (const sycl::queue &recorded : block->queues) {
            if (recorded == q) {
                return true;
            }
        }
        block->queues.push_back(q);
        return true;
    } catch (...) {
        return false;
    }
}

void MemoryPool::set_self(Block *block,
                          const std::shared_ptr<void> &owner) noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    block->self = owner;
}

std::shared_ptr<void> MemoryPool::owner_at(const void *ptr) noexcept
{
    const char *p = static_cast<const char *>(ptr);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = allocations_.upper_bound(p);
    if (it == allocations_.begin()) {
        return nullptr;
    }
    --it;
    for (Block *block = it->second; block; block = block->next) {
        if (p < block->ptr) {
            break;
        }
        if (p < block->ptr + block->size) {
            return block->self.lock();
        }
    }
    return nullptr;
}

bool MemoryPool::owned_by(Block *block, const sycl::queue &q) noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    return block->owner && *block->owner == q;
}

void MemoryPool::empty_cache(bool wait) noexcept
{
    std::vector<void *> to_free;
    std::vector<sycl::event> barriers;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        reuse_released(true, to_free);
        // work on the owning queue may still use its free blocks
        for (OwnedFreeLists &owned : owned_free_) {
            std::vector<Block *> blocks;
            try {
                for (bool is_small : {true, false}) {
                    const FreeBlocks &free_set = owned.lists.of(is_small);
                    blocks.insert(blocks.end(), free_set.begin(),
                                  free_set.end());
                }
                fence(owned.owner, blocks);
            } catch (...) {
                // stays cached
            }
        }
        drop_empty_owned_lists();
        if (wait) {
            // also those fenced earlier, which are not yet free
            try {
                for (const Block *block : released_) {
                    if (block->fence &&
                        (barriers.empty() || barriers.back() != *block->fence))
                    {
                        barriers.push_back(*block->fence);
                    }
                }
            } catch (...) {
                // the rest stay pending
            }
        }
    }
    if (wait) {
        for (sycl::event &e : barriers) {
            try {
                e.wait();
            } catch (...) {
                // the blocks stay pending until the barrier reports complete
            }
        }
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        reuse_released(true, to_free);
        for (bool is_small : {true, false}) {
            FreeBlocks &free_set = free_.of(is_small);
            for (auto it = free_set.begin(); it != free_set.end();) {
                Block *block = *it;
                if (block->prev || block->next) {
                    ++it;
                    continue;
                }
                remove_cached(block->size);
                remove_reserved(block->size);
                it = free_set.erase(it);
                allocations_.erase(block->ptr);
                add_to_free(to_free, block->ptr, ctx_);
                delete block;
            }
        }
    }
    for (void *ptr : to_free) {
        sycl_free(ptr);
    }
}

MemoryPool::Block *
MemoryPool::allocate_after_released(std::size_t nbytes,
                                    const sycl::queue *q) noexcept
{
    if (fails_fast(nbytes)) {
        return nullptr;
    }
    for (std::size_t batch = 1;; batch *= 2) {
        std::vector<sycl::event> uses;
        std::size_t waited = 0;
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            for (Block *block : released_) {
                if (waited == batch) {
                    break;
                }
                drop_completed(block->uses);
                if (!block->uses.empty()) {
                    uses.insert(uses.end(), block->uses.begin(),
                                block->uses.end());
                    ++waited;
                }
            }
        } catch (...) {
            return nullptr;
        }
        for (sycl::event &e : uses) {
            try {
                e.wait();
            } catch (...) {
                // the block stays released until the event reports complete
            }
        }

        empty_cache(true);
        if (Block *block = allocate(nbytes, q, false)) {
            return block;
        }
        if (waited < batch) {
            return nullptr;
        }
    }
}

MemoryPoolStats MemoryPool::stats() noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    MemoryPoolStats stats = stats_;
    stats.free_blocks = free_.small.size() + free_.large.size();
    for (const OwnedFreeLists &owned : owned_free_) {
        stats.free_blocks +=
            owned.lists.small.size() + owned.lists.large.size();
    }
    return stats;
}

void MemoryPool::reset_peak_stats() noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.peak_used_bytes = stats_.used_bytes;
    stats_.peak_reserved_bytes = stats_.reserved_bytes;
}

void MemoryPool::add_used(std::size_t nbytes)
{
    stats_.used_bytes += nbytes;
    stats_.peak_used_bytes =
        std::max(stats_.peak_used_bytes, stats_.used_bytes);
    MemoryPoolRegistry::add_used(nbytes);
}

void MemoryPool::remove_used(std::size_t nbytes)
{
    stats_.used_bytes -= nbytes;
    MemoryPoolRegistry::remove_used(nbytes);
}

void MemoryPool::add_pending(std::size_t nbytes)
{
    stats_.pending_bytes += nbytes;
    MemoryPoolRegistry::add_pending(nbytes);
}

void MemoryPool::remove_pending(std::size_t nbytes)
{
    stats_.pending_bytes -= nbytes;
    MemoryPoolRegistry::remove_pending(nbytes);
}

void MemoryPool::add_cached(std::size_t nbytes)
{
    stats_.cached_bytes += nbytes;
    MemoryPoolRegistry::add_cached(nbytes);
}

void MemoryPool::remove_cached(std::size_t nbytes)
{
    stats_.cached_bytes -= nbytes;
    MemoryPoolRegistry::remove_cached(nbytes);
}

// counts a USM allocation made
void MemoryPool::add_reserved(std::size_t nbytes)
{
    stats_.reserved_bytes += nbytes;
    stats_.peak_reserved_bytes =
        std::max(stats_.peak_reserved_bytes, stats_.reserved_bytes);
    ++stats_.allocations;
    MemoryPoolRegistry::add_reserved(nbytes);
}

// counts a USM allocation about to be freed
void MemoryPool::remove_reserved(std::size_t nbytes)
{
    stats_.reserved_bytes -= nbytes;
    ++stats_.frees;
    MemoryPoolRegistry::remove_reserved(nbytes);
}

std::size_t MemoryPool::reserved_bytes() noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_.reserved_bytes;
}

void MemoryPool::reuse_completed() noexcept
{
    std::vector<void *> to_free;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        reuse_released(false, to_free);
    }
    for (void *ptr : to_free) {
        sycl_free(ptr);
    }
}

void MemoryPool::cached_ages(
    std::vector<std::pair<std::uint64_t, std::size_t>> &ages)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto collect = [&ages](const FreeLists &lists) {
        for (bool is_small : {true, false}) {
            for (const Block *block : lists.of(is_small)) {
                if (!block->prev && !block->next) {
                    ages.emplace_back(block->freed_at,
                                      block->owner ? 0 : block->size);
                }
            }
        }
    };
    collect(free_);
    for (const OwnedFreeLists &owned : owned_free_) {
        collect(owned.lists);
    }
}

void MemoryPool::release_cached(std::uint64_t max_age) noexcept
{
    std::vector<void *> to_free;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            std::vector<Block *> old;
            auto collect = [&old, max_age](const FreeLists &lists) {
                for (bool is_small : {true, false}) {
                    for (Block *block : lists.of(is_small)) {
                        if (!block->prev && !block->next &&
                            block->freed_at <= max_age)
                        {
                            old.push_back(block);
                        }
                    }
                }
            };
            collect(free_);
            for (const OwnedFreeLists &owned : owned_free_) {
                collect(owned.lists);
            }
            for (Block *block : old) {
                if (block->owner) {
                    // work on its owner may still use it
                    std::vector<Block *> one{block};
                    fence(*block->owner, one);
                    continue;
                }
                erase_free(block);
                remove_cached(block->size);
                remove_reserved(block->size);
                allocations_.erase(block->ptr);
                add_to_free(to_free, block->ptr, ctx_);
                delete block;
            }
        } catch (...) {
        }
        drop_empty_owned_lists();
    }
    for (void *ptr : to_free) {
        sycl_free(ptr);
    }
}

bool MemoryPool::unused() noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_.reserved_bytes == 0;
}

// expects mutex_ to be held; returns the USM allocation to free, if any
void *MemoryPool::make_free(Block *block)
{
    add_cached(block->size);
    block->free = true;

    if (Block *prev = block->prev;
        prev && prev->free && same_owner_or_none(prev, block))
    {
        erase_free(prev);
        prev->size += block->size;
        prev->next = block->next;
        if (block->next) {
            block->next->prev = prev;
        }
        if (!prev->owner) {
            prev->owner = std::move(block->owner);
        }
        delete block;
        block = prev;
    }
    if (Block *next = block->next;
        next && next->free && same_owner_or_none(block, next))
    {
        erase_free(next);
        block->size += next->size;
        block->next = next->next;
        if (next->next) {
            next->next->prev = block;
        }
        if (!block->owner) {
            block->owner = std::move(next->owner);
        }
        delete next;
    }
    drop_empty_owned_lists();

    const bool whole = !block->prev && !block->next;
    if (whole && MemoryPoolRegistry::cache_exceeded()) {
        if (!block->owner) {
            remove_cached(block->size);
            remove_reserved(block->size);
            allocations_.erase(block->ptr);
            void *ptr = block->ptr;
            delete block;
            return ptr;
        }
        // freed once the work on its owner that may use it has completed
        try {
            std::vector<Block *> blocks{block};
            if (fence(*block->owner, blocks)) {
                return nullptr;
            }
        } catch (...) {
            // stays cached
        }
    }
    block->freed_at = MemoryPoolRegistry::next_free_age();
    try {
        insert_free(block);
    } catch (...) {
        // leaked, never merged with its neighbours again
        block->free = false;
        remove_cached(block->size);
    }
    return nullptr;
}

// expects mutex_ to be held; makes the released blocks whose uses have
// completed free, stopping at the first that is still in use unless `all`
void MemoryPool::reuse_released(bool all, std::vector<void *> &to_free)
{
    std::size_t kept = 0;
    bool stopped = false;
    // by index, as make_free may fence a block, appending it
    for (std::size_t i = 0; i < released_.size(); ++i) {
        Block *block = released_[i];
        if (!stopped) {
            drop_completed(block->uses);
        }
        if (!stopped && block->uses.empty()) {
            remove_pending(block->size);
            block->fence.reset();
            if (void *ptr = make_free(block)) {
                add_to_free(to_free, ptr, ctx_);
            }
        }
        else {
            stopped = !all;
            released_[kept++] = block;
        }
    }
    released_.resize(kept);
}

std::optional<sycl::queue>
MemoryPool::owner_for(const sycl::queue *q) const noexcept
{
    if (!q || kind_ != sycl::usm::alloc::device) {
        // the host accesses host and shared USM outside any queue's order
        return std::nullopt;
    }
    try {
        if (q->is_in_order()) {
            return *q;
        }
    } catch (...) {
    }
    return std::nullopt;
}

// expects mutex_ to be held
MemoryPool::FreeLists *
MemoryPool::find_lists(const std::optional<sycl::queue> &owner)
{
    if (!owner) {
        return &free_;
    }
    for (OwnedFreeLists &owned : owned_free_) {
        if (owned.owner == *owner) {
            return &owned.lists;
        }
    }
    return nullptr;
}

// expects mutex_ to be held
MemoryPool::FreeLists &
MemoryPool::lists(const std::optional<sycl::queue> &owner)
{
    if (FreeLists *found = find_lists(owner)) {
        return *found;
    }
    owned_free_.push_back(OwnedFreeLists{*owner, FreeLists{}});
    return owned_free_.back().lists;
}

// expects mutex_ to be held
void MemoryPool::erase_free(Block *block)
{
    if (FreeLists *found = find_lists(block->owner)) {
        found->of(block->small).erase(block);
    }
}

// expects mutex_ to be held
void MemoryPool::insert_free(Block *block)
{
    lists(block->owner).of(block->small).insert(block);
}

// expects mutex_ to be held; releases the queues that own no free block
void MemoryPool::drop_empty_owned_lists()
{
    owned_free_.remove_if(
        [](const OwnedFreeLists &owned) { return owned.lists.empty(); });
}

// expects mutex_ to be held; whether a free block of at least `size` may serve
// a request of `size`
bool MemoryPool::fits(const Block *block, std::size_t size, bool small) const
{
    if (small) {
        return true;
    }
    const std::size_t max_split = MemoryPoolRegistry::get_max_split_size();
    return !(block->size >= max_split &&
             (size < max_split || block->size - size > small_block_limit));
}

// expects mutex_ to be held; takes a free block owned by `owner`, or by no
// queue
MemoryPool::Block *
MemoryPool::take_free(std::size_t size,
                      bool small,
                      const std::optional<sycl::queue> &owner)
{
    Block probe{nullptr, size, true, small, nullptr, nullptr};
    auto take_from = [&](FreeLists *found) -> Block * {
        if (!found) {
            return nullptr;
        }
        FreeBlocks &free_set = found->of(small);
        auto it = free_set.lower_bound(&probe);
        // no later block, being larger, fits either
        if (it == free_set.end() || !fits(*it, size, small)) {
            return nullptr;
        }
        Block *block = *it;
        free_set.erase(it);
        block->free = false;
        remove_cached(block->size);
        return block;
    };

    Block *block = nullptr;
    if (owner) {
        block = take_from(find_lists(owner));
    }
    if (!block) {
        block = take_from(&free_);
    }
    drop_empty_owned_lists();
    return block;
}

// expects mutex_ to be held; fences the free block of each other owner that
// would have served a request of `size`
void MemoryPool::fence_other_owners(std::size_t size,
                                    bool small,
                                    const std::optional<sycl::queue> &owner)
{
    Block probe{nullptr, size, true, small, nullptr, nullptr};
    for (OwnedFreeLists &owned : owned_free_) {
        if (owner && owned.owner == *owner) {
            continue;
        }
        const FreeBlocks &free_set = owned.lists.of(small);
        auto it = free_set.lower_bound(&probe);
        if (it == free_set.end() || !fits(*it, size, small)) {
            continue;
        }
        try {
            std::vector<Block *> blocks{*it};
            fence(owned.owner, blocks);
        } catch (...) {
        }
    }
    drop_empty_owned_lists();
}

// expects mutex_ to be held; makes free blocks of `owner` released and owned
// by no queue, reused once a barrier on `owner` completes, as work submitted
// to it before then may use them; on failure they stay free and owned
bool MemoryPool::fence(const sycl::queue &owner, std::vector<Block *> &blocks)
{
    if (blocks.empty()) {
        return false;
    }
    sycl::event e;
    try {
        // `owner` may be a block's, which is reset below
        sycl::queue q = owner;
        released_.reserve(released_.size() + blocks.size());
        e = submit_barrier(q);
        for (Block *block : blocks) {
            block->uses.reserve(1);
        }
    } catch (...) {
        return false;
    }
    for (Block *block : blocks) {
        if (block->free) {
            erase_free(block);
        }
        remove_cached(block->size);
        block->free = false;
        block->owner.reset();
        block->uses.push_back(e);
        block->fence = e;
        released_.push_back(block);
        add_pending(block->size);
    }
    return true;
}

// expects mutex_ to be held; leaves `block` whole if splitting fails
void MemoryPool::split(Block *block, std::size_t size)
{
    const std::size_t rem = block->size - size;
    const bool worth_it =
        block->small
            ? rem >= block_granularity
            : rem > small_block_limit &&
                  block->size < MemoryPoolRegistry::get_max_split_size();
    if (!worth_it) {
        return;
    }
    Block *rest = new (std::nothrow)
        Block{block->ptr + size, rem, true, block->small, block, block->next};
    if (!rest) {
        return;
    }
    try {
        rest->owner = block->owner;
        rest->freed_at = MemoryPoolRegistry::next_free_age();
        insert_free(rest);
    } catch (...) {
        delete rest;
        return;
    }
    if (block->next) {
        block->next->prev = rest;
    }
    block->next = rest;
    block->size = size;
    add_cached(rem);
}

char *MemoryPool::sycl_malloc(std::size_t nbytes) noexcept
{
    // aligned so that blocks are, as SYCL implementations differ in the
    // alignment of plain allocations
    constexpr std::size_t align = block_granularity;
    try {
        switch (kind_) {
        case sycl::usm::alloc::host:
            return static_cast<char *>(
                sycl::aligned_alloc_host(align, nbytes, ctx_));
        case sycl::usm::alloc::device:
            return static_cast<char *>(
                sycl::aligned_alloc_device(align, nbytes, dev_, ctx_));
        case sycl::usm::alloc::shared:
            return static_cast<char *>(
                sycl::aligned_alloc_shared(align, nbytes, dev_, ctx_));
        default:
            return nullptr;
        }
    } catch (...) {
        return nullptr;
    }
}

void MemoryPool::sycl_free(void *ptr) noexcept
{
    try {
        sycl::free(ptr, ctx_);
    } catch (const std::exception &e) {
        std::cout << "Call to sycl::free caught an exception: " << e.what()
                  << std::endl;
    }
}

} // namespace memory
} // namespace dpctl
