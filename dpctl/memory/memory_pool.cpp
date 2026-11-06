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
#include <sycl/sycl.hpp>
#include <vector>

#include "memory_pool.hpp"
#include "memory_pool_registry.hpp"

namespace dpctl
{
namespace memory
{

namespace
{

constexpr std::size_t block_granularity = 512;
// requests up to this size come from small allocations, and blocks of large
// allocations are only split if more than this would be left over
constexpr std::size_t small_block_limit = std::size_t(1) << 20;
constexpr std::size_t small_allocation_size = std::size_t(2) << 20;
// large allocations are rounded up to this, so that blocks of nearby sizes
// can be reused for each other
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

MemoryPool::Block *MemoryPool::allocate(std::size_t nbytes) noexcept
{
    const std::size_t size = round_up(nbytes, block_granularity);
    if (size == 0) {
        return nullptr;
    }
    const bool small = size <= small_block_limit;

    std::vector<void *> to_free;
    Block *block = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        reuse_released(false, to_free);
        block = take_free(size, small);
        if (!block && !released_.empty()) {
            reuse_released(true, to_free);
            block = take_free(size, small);
        }
        if (block) {
            split(block, size);
            add_used(block->size);
        }
    }
    for (void *ptr : to_free) {
        sycl_free(ptr);
    }
    if (block) {
        return block;
    }

    const std::size_t alloc_size =
        small ? small_allocation_size : round_up(size, large_allocation_step);
    char *ptr = sycl_malloc(alloc_size);
    if (ptr) {
        block = new (std::nothrow)
            Block{ptr, alloc_size, false, small, nullptr, nullptr};
        if (!block) {
            sycl_free(ptr);
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!block) {
        ++stats_.failed_allocations;
        MemoryPoolRegistry::count_failed_allocation();
        return nullptr;
    }
    add_reserved(alloc_size);
    split(block, size);
    add_used(block->size);
    return block;
}

void MemoryPool::release(Block *block) noexcept
{
    std::vector<void *> to_free;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        remove_used(block->size);

        drop_completed(block->uses);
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
        reuse_released(false, to_free);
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
            drop_completed(uses);
            block->prune_at = std::max<std::size_t>(8, 2 * uses.size());
        }
        uses.push_back(e);
        return true;
    } catch (...) {
        return false;
    }
}

void MemoryPool::empty_cache() noexcept
{
    std::vector<void *> to_free;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        reuse_released(true, to_free);
        for (FreeBlocks *free_set : {&free_small_, &free_large_}) {
            for (auto it = free_set->begin(); it != free_set->end();) {
                Block *block = *it;
                if (block->prev || block->next) {
                    ++it;
                    continue;
                }
                remove_cached(block->size);
                remove_reserved(block->size);
                it = free_set->erase(it);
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
MemoryPool::allocate_after_released(std::size_t nbytes) noexcept
{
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

        empty_cache();
        if (Block *block = allocate(nbytes)) {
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
    stats.free_blocks = free_small_.size() + free_large_.size();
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

bool MemoryPool::unused() noexcept
{
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_.reserved_bytes == 0;
}

// expects mutex_ to be held; returns the USM allocation to free, if any
void *MemoryPool::make_free(Block *block)
{
    FreeBlocks &free_set = free_blocks(block->small);

    add_cached(block->size);
    block->free = true;

    if (Block *prev = block->prev; prev && prev->free) {
        free_set.erase(prev);
        prev->size += block->size;
        prev->next = block->next;
        if (block->next) {
            block->next->prev = prev;
        }
        delete block;
        block = prev;
    }
    if (Block *next = block->next; next && next->free) {
        free_set.erase(next);
        block->size += next->size;
        block->next = next->next;
        if (next->next) {
            next->next->prev = block;
        }
        delete next;
    }

    const bool whole = !block->prev && !block->next;
    if (whole && MemoryPoolRegistry::cache_exceeded()) {
        remove_cached(block->size);
        remove_reserved(block->size);
        void *ptr = block->ptr;
        delete block;
        return ptr;
    }
    try {
        free_set.insert(block);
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
    for (Block *block : released_) {
        if (!stopped) {
            drop_completed(block->uses);
        }
        if (!stopped && block->uses.empty()) {
            remove_pending(block->size);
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

// expects mutex_ to be held
MemoryPool::Block *MemoryPool::take_free(std::size_t size, bool small)
{
    FreeBlocks &free_set = free_blocks(small);
    Block probe{nullptr, size, true, small, nullptr, nullptr};
    auto it = free_set.lower_bound(&probe);
    if (it == free_set.end()) {
        return nullptr;
    }
    Block *block = *it;
    if (!small) {
        const std::size_t max_split = MemoryPoolRegistry::get_max_split_size();
        // no later block, being larger, fits either
        if (block->size >= max_split &&
            (size < max_split || block->size - size > small_block_limit))
        {
            return nullptr;
        }
    }
    free_set.erase(it);
    block->free = false;
    remove_cached(block->size);
    return block;
}

// expects mutex_ to be held; leaves `block` whole if splitting fails
void MemoryPool::split(Block *block, std::size_t size)
{
    const std::size_t rem = block->size - size;
    const bool worth_it =
        block->small ? rem >= block_granularity : rem > small_block_limit;
    if (!worth_it) {
        return;
    }
    Block *rest = new (std::nothrow)
        Block{block->ptr + size, rem, true, block->small, block, block->next};
    if (!rest) {
        return;
    }
    try {
        free_blocks(block->small).insert(rest);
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
    try {
        switch (kind_) {
        case sycl::usm::alloc::host:
            return static_cast<char *>(sycl::malloc_host(nbytes, ctx_));
        case sycl::usm::alloc::device:
            return static_cast<char *>(sycl::malloc_device(nbytes, dev_, ctx_));
        case sycl::usm::alloc::shared:
            return static_cast<char *>(sycl::malloc_shared(nbytes, dev_, ctx_));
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
