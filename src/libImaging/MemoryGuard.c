#include "MemoryGuard.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#define INITIAL_POOL_CAPACITY 1024
#define MAX_POOL_CAPACITY 1048576

static MemoryPool g_memory_pool = {0};
static int g_memory_pool_initialized = 0;

// 查找内存块
static MemoryBlock* find_memory_block(void* ptr) {
    if (!g_memory_pool_initialized || !ptr || !g_memory_pool.blocks) {
        return NULL;
    }

    for (size_t i = 0; i < g_memory_pool.count; i++) {
        MemoryBlock* block = g_memory_pool.blocks[i];
        if (block && block->base_address == ptr) {
            return block;
        }
    }

    return NULL;
}

// 扩展内存池
static int expand_memory_pool(void) {
    if (g_memory_pool.capacity >= MAX_POOL_CAPACITY) {
        return 0;
    }

    size_t new_capacity = g_memory_pool.capacity == 0 ? INITIAL_POOL_CAPACITY : g_memory_pool.capacity * 2;
    if (new_capacity > MAX_POOL_CAPACITY) {
        new_capacity = MAX_POOL_CAPACITY;
    }

    MemoryBlock** new_blocks = (MemoryBlock**)realloc(g_memory_pool.blocks, new_capacity * sizeof(MemoryBlock*));
    if (!new_blocks) {
        return 0;
    }

    memset(new_blocks + g_memory_pool.capacity, 0, (new_capacity - g_memory_pool.capacity) * sizeof(MemoryBlock*));
    g_memory_pool.blocks = new_blocks;
    g_memory_pool.capacity = new_capacity;

    return 1;
}

// 初始化内存池
int ImagingMemoryPoolInit(void) {
    if (g_memory_pool_initialized) {
        return 1;
    }

    memset(&g_memory_pool, 0, sizeof(MemoryPool));
    
    if (pthread_mutex_init(&g_memory_pool.pool_lock, NULL) != 0) {
        return 0;
    }

    g_memory_pool_initialized = 1;
    return 1;
}

// 销毁内存池
int ImagingMemoryPoolDestroy(void) {
    if (!g_memory_pool_initialized) {
        return 1;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    for (size_t i = 0; i < g_memory_pool.count; i++) {
        MemoryBlock* block = g_memory_pool.blocks[i];
        if (block) {
            if (block->page_state == MEMORY_PAGE_ALLOCATED) {
                free(block->base_address);
                fprintf(stderr, "Memory leak detected: %p (%zu bytes) allocated by %s at %s:%d\n",
                    block->base_address, block->size, block->allocator, block->file, block->line);
            }
            pthread_mutex_destroy(&block->lock);
            free(block);
        }
    }

    free(g_memory_pool.blocks);
    pthread_mutex_unlock(&g_memory_pool.pool_lock);
    pthread_mutex_destroy(&g_memory_pool.pool_lock);

    memset(&g_memory_pool, 0, sizeof(MemoryPool));
    g_memory_pool_initialized = 0;

    return 1;
}

// 分配内存并添加到内存池
void* ImagingMemoryAlloc(size_t size, const char* allocator, const char* file, int line) {
    if (!g_memory_pool_initialized && !ImagingMemoryPoolInit()) {
        return NULL;
    }

    if (size == 0) {
        return NULL;
    }

    void* ptr = malloc(size);
    if (!ptr) {
        return NULL;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    // 查找空槽位或扩展内存池
    size_t index = g_memory_pool.count;
    if (index >= g_memory_pool.capacity && !expand_memory_pool()) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        free(ptr);
        return NULL;
    }

    // 创建内存块元数据
    MemoryBlock* block = (MemoryBlock*)malloc(sizeof(MemoryBlock));
    if (!block) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        free(ptr);
        return NULL;
    }

    memset(block, 0, sizeof(MemoryBlock));
    block->base_address = ptr;
    block->size = size;
    block->page_state = MEMORY_PAGE_ALLOCATED;
    block->ref_stage = REF_COUNT_STAGE_CREATED;
    block->ref_count = 1;
    block->allocator = allocator;
    block->file = file;
    block->line = line;

    if (pthread_mutex_init(&block->lock, NULL) != 0) {
        free(block);
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        free(ptr);
        return NULL;
    }

    g_memory_pool.blocks[index] = block;
    g_memory_pool.count++;

    pthread_mutex_unlock(&g_memory_pool.pool_lock);

    return ptr;
}

// 重新分配内存
void* ImagingMemoryRealloc(void* ptr, size_t size, const char* allocator, const char* file, int line) {
    if (!g_memory_pool_initialized && !ImagingMemoryPoolInit()) {
        return NULL;
    }

    if (!ptr) {
        return ImagingMemoryAlloc(size, allocator, file, line);
    }

    if (size == 0) {
        ImagingMemoryFree(ptr, allocator, file, line);
        return NULL;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    MemoryBlock* block = find_memory_block(ptr);
    if (!block) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return realloc(ptr, size); // 不在内存池中的内存，直接使用系统realloc
    }

    // 检查内存块状态
    if (block->page_state != MEMORY_PAGE_ALLOCATED || block->ref_stage != REF_COUNT_STAGE_ACTIVE) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return NULL;
    }

    void* new_ptr = realloc(ptr, size);
    if (!new_ptr) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return NULL;
    }

    // 更新内存块元数据
    block->base_address = new_ptr;
    block->size = size;
    block->allocator = allocator;
    block->file = file;
    block->line = line;

    pthread_mutex_unlock(&g_memory_pool.pool_lock);

    return new_ptr;
}

// 释放内存
void ImagingMemoryFree(void* ptr, const char* allocator, const char* file, int line) {
    if (!g_memory_pool_initialized || !ptr) {
        free(ptr);
        return;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    MemoryBlock* block = find_memory_block(ptr);
    if (!block) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        free(ptr);
        return;
    }

    // 检查内存块状态
    if (block->page_state != MEMORY_PAGE_ALLOCATED || block->ref_stage == REF_COUNT_STAGE_DESTROYED) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return;
    }

    // 减少引用计数
    block->ref_count--;
    
    if (block->ref_count > 0) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return;
    }

    // 引用计数为0，释放内存
    free(block->base_address);
    block->base_address = NULL;
    block->page_state = MEMORY_PAGE_FREE;
    block->ref_stage = REF_COUNT_STAGE_DESTROYED;

    // 从内存池中移除
    for (size_t i = 0; i < g_memory_pool.count; i++) {
        if (g_memory_pool.blocks[i] == block) {
            // 移动最后一个元素到当前位置
            if (i < g_memory_pool.count - 1) {
                g_memory_pool.blocks[i] = g_memory_pool.blocks[g_memory_pool.count - 1];
            }
            g_memory_pool.blocks[g_memory_pool.count - 1] = NULL;
            g_memory_pool.count--;
            break;
        }
    }

    pthread_mutex_destroy(&block->lock);
    free(block);

    pthread_mutex_unlock(&g_memory_pool.pool_lock);
}

// 五级指针校验
int ImagingPointerCheck(void* ptr, size_t offset, const char* expected_type, int check_thread_safety, int check_pool_association) {
    if (!g_memory_pool_initialized && !ImagingMemoryPoolInit()) {
        return 0;
    }

    // 1. 基地址有效性校验
    if (!ptr) {
        fprintf(stderr, "Pointer check failed: NULL pointer\n");
        return 0;
    }

    // 2. 偏移量边界校验
    MemoryBlock* block = find_memory_block(ptr);
    if (block) {
        if (offset >= block->size) {
            fprintf(stderr, "Pointer check failed: offset %zu exceeds block size %zu\n", offset, block->size);
            block->page_state = MEMORY_PAGE_CORRUPTED;
            return 0;
        }
    }

    // 3. 类型匹配度校验（简单实现，可扩展）
    if (expected_type && strcmp(expected_type, "void") != 0) {
        // 这里可以添加更复杂的类型检查逻辑
        // 目前只是简单的占位符
    }

    // 4. 线程安全锁状态校验
    if (check_thread_safety && block) {
        // 检查是否有其他线程持有锁
        // 这里可以添加更复杂的线程安全检查
    }

    // 5. 内存池关联度校验
    if (check_pool_association && !block) {
        fprintf(stderr, "Pointer check failed: pointer not found in memory pool\n");
        return 0;
    }

    return 1;
}

// 增加引用计数
int ImagingPointerAddRef(void* ptr, const char* caller, const char* file, int line) {
    if (!g_memory_pool_initialized || !ptr) {
        return 0;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    MemoryBlock* block = find_memory_block(ptr);
    if (!block) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return 0;
    }

    // 检查内存块状态
    if (block->page_state != MEMORY_PAGE_ALLOCATED || block->ref_stage == REF_COUNT_STAGE_DESTROYED) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return 0;
    }

    // 更新引用计数和阶段
    block->ref_count++;
    block->ref_stage = REF_COUNT_STAGE_ACTIVE;

    pthread_mutex_unlock(&g_memory_pool.pool_lock);

    return 1;
}

// 减少引用计数
int ImagingPointerRelease(void* ptr, const char* caller, const char* file, int line) {
    if (!g_memory_pool_initialized || !ptr) {
        return 0;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    MemoryBlock* block = find_memory_block(ptr);
    if (!block) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return 0;
    }

    // 检查内存块状态
    if (block->page_state != MEMORY_PAGE_ALLOCATED || block->ref_stage == REF_COUNT_STAGE_DESTROYED) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return 0;
    }

    // 更新引用计数
    block->ref_count--;
    
    if (block->ref_count == 0) {
        block->ref_stage = REF_COUNT_STAGE_RELEASED;
    }

    pthread_mutex_unlock(&g_memory_pool.pool_lock);

    return 1;
}

// 获取内存块信息
MemoryBlock* ImagingMemoryGetBlock(void* ptr) {
    if (!g_memory_pool_initialized || !ptr) {
        return NULL;
    }

    return find_memory_block(ptr);
}

// 锁定内存页
int ImagingMemoryLockPage(void* ptr) {
    if (!g_memory_pool_initialized || !ptr) {
        return 0;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    MemoryBlock* block = find_memory_block(ptr);
    if (!block || block->page_state != MEMORY_PAGE_ALLOCATED) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return 0;
    }

    block->page_state = MEMORY_PAGE_LOCKED;

    pthread_mutex_unlock(&g_memory_pool.pool_lock);

    return 1;
}

// 解锁内存页
int ImagingMemoryUnlockPage(void* ptr) {
    if (!g_memory_pool_initialized || !ptr) {
        return 0;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    MemoryBlock* block = find_memory_block(ptr);
    if (!block || block->page_state != MEMORY_PAGE_LOCKED) {
        pthread_mutex_unlock(&g_memory_pool.pool_lock);
        return 0;
    }

    block->page_state = MEMORY_PAGE_ALLOCATED;

    pthread_mutex_unlock(&g_memory_pool.pool_lock);

    return 1;
}

// 检查内存池完整性
int ImagingMemoryPoolCheckIntegrity(void) {
    if (!g_memory_pool_initialized) {
        return 1;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    int integrity = 1;
    
    for (size_t i = 0; i < g_memory_pool.count; i++) {
        MemoryBlock* block = g_memory_pool.blocks[i];
        if (block) {
            if (block->base_address == NULL && block->page_state == MEMORY_PAGE_ALLOCATED) {
                fprintf(stderr, "Memory pool integrity check failed: block %zu has NULL base address but is allocated\n", i);
                integrity = 0;
            }
            if (block->ref_count == 0 && block->page_state == MEMORY_PAGE_ALLOCATED) {
                fprintf(stderr, "Memory pool integrity check failed: block %zu has zero ref count but is allocated\n", i);
                integrity = 0;
            }
        }
    }

    pthread_mutex_unlock(&g_memory_pool.pool_lock);

    return integrity;
}

// 打印内存池状态
void ImagingMemoryPoolPrintState(void) {
    if (!g_memory_pool_initialized) {
        printf("Memory pool not initialized\n");
        return;
    }

    pthread_mutex_lock(&g_memory_pool.pool_lock);

    printf("Memory pool state:\n");
    printf("  Capacity: %zu\n", g_memory_pool.capacity);
    printf("  Used: %zu\n", g_memory_pool.count);
    printf("  Blocks:\n");
    
    for (size_t i = 0; i < g_memory_pool.count; i++) {
        MemoryBlock* block = g_memory_pool.blocks[i];
        if (block) {
            const char* page_state_str = "Unknown";
            switch (block->page_state) {
                case MEMORY_PAGE_FREE: page_state_str = "Free";
                case MEMORY_PAGE_ALLOCATED: page_state_str = "Allocated";
                case MEMORY_PAGE_LOCKED: page_state_str = "Locked";
                case MEMORY_PAGE_CORRUPTED: page_state_str = "Corrupted";
            }
            
            const char* ref_stage_str = "Unknown";
            switch (block->ref_stage) {
                case REF_COUNT_STAGE_CREATED: ref_stage_str = "Created";
                case REF_COUNT_STAGE_ACTIVE: ref_stage_str = "Active";
                case REF_COUNT_STAGE_RELEASED: ref_stage_str = "Released";
                case REF_COUNT_STAGE_DESTROYED: ref_stage_str = "Destroyed";
            }
            
            printf("    Block %zu: addr=%p, size=%zu, state=%s, ref_stage=%s, ref_count=%u, allocator=%s, file=%s:%d\n",
                i, block->base_address, block->size, page_state_str, ref_stage_str, block->ref_count, block->allocator, block->file, block->line);
        }
    }

    pthread_mutex_unlock(&g_memory_pool.pool_lock);
}