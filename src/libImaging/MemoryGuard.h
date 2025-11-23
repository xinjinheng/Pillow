#ifndef MEMORY_GUARD_H
#define MEMORY_GUARD_H

#include "Imaging.h"
#include <stdint.h>
#include <pthread.h>

// 内存页状态枚举
typedef enum {
    MEMORY_PAGE_FREE = 0,
    MEMORY_PAGE_ALLOCATED,
    MEMORY_PAGE_LOCKED,
    MEMORY_PAGE_CORRUPTED
} MemoryPageState;

// 引用计数阶段枚举
typedef enum {
    REF_COUNT_STAGE_CREATED = 0,
    REF_COUNT_STAGE_ACTIVE,
    REF_COUNT_STAGE_RELEASED,
    REF_COUNT_STAGE_DESTROYED
} RefCountStage;

// 内存块元数据
typedef struct {
    void* base_address;
    size_t size;
    MemoryPageState page_state;
    RefCountStage ref_stage;
    uint32_t ref_count;
    pthread_mutex_t lock;
    const char* allocator;
    const char* file;
    int line;
} MemoryBlock;

// 内存池管理
typedef struct {
    MemoryBlock** blocks;
    size_t count;
    size_t capacity;
    pthread_mutex_t pool_lock;
} MemoryPool;

// 初始化内存池
int ImagingMemoryPoolInit(void);

// 销毁内存池
int ImagingMemoryPoolDestroy(void);

// 分配内存并添加到内存池
void* ImagingMemoryAlloc(size_t size, const char* allocator, const char* file, int line);

// 重新分配内存
void* ImagingMemoryRealloc(void* ptr, size_t size, const char* allocator, const char* file, int line);

// 释放内存
void ImagingMemoryFree(void* ptr, const char* allocator, const char* file, int line);

// 五级指针校验
int ImagingPointerCheck(void* ptr, size_t offset, const char* expected_type, int check_thread_safety, int check_pool_association);

// 增加引用计数
int ImagingPointerAddRef(void* ptr, const char* caller, const char* file, int line);

// 减少引用计数
int ImagingPointerRelease(void* ptr, const char* caller, const char* file, int line);

// 获取内存块信息
MemoryBlock* ImagingMemoryGetBlock(void* ptr);

// 锁定内存页
int ImagingMemoryLockPage(void* ptr);

// 解锁内存页
int ImagingMemoryUnlockPage(void* ptr);

// 检查内存池完整性
int ImagingMemoryPoolCheckIntegrity(void);

// 打印内存池状态
void ImagingMemoryPoolPrintState(void);

// 宏定义方便使用
#define IMAGING_MALLOC(size) ImagingMemoryAlloc(size, __FUNCTION__, __FILE__, __LINE__)
#define IMAGING_REALLOC(ptr, size) ImagingMemoryRealloc(ptr, size, __FUNCTION__, __FILE__, __LINE__)
#define IMAGING_FREE(ptr) ImagingMemoryFree(ptr, __FUNCTION__, __FILE__, __LINE__)
#define IMAGING_PTR_CHECK(ptr, offset, type) ImagingPointerCheck(ptr, offset, type, 1, 1)
#define IMAGING_ADD_REF(ptr) ImagingPointerAddRef(ptr, __FUNCTION__, __FILE__, __LINE__)
#define IMAGING_RELEASE_REF(ptr) ImagingPointerRelease(ptr, __FUNCTION__, __FILE__, __LINE__)

#endif // MEMORY_GUARD_H