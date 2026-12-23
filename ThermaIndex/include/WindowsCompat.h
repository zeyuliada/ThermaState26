//
// Windows Compatibility Layer
// Provides Windows equivalents for Linux/Unix functions
//

#ifndef WINDOWS_COMPAT_H
#define WINDOWS_COMPAT_H

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <process.h>
#include <direct.h>
#include <sys/stat.h>
#include <time.h>
#include <thread>
#include <chrono>

// unistd.h replacements
#define sleep(x) Sleep((x) * 1000)
#define usleep(x) Sleep((x) / 1000)

// fork() replacement - returns 0 in child, process ID in parent, -1 on error
// Note: Windows doesn't have fork(), so we use _spawn or CreateProcess
// WARNING: This is a stub implementation. For actual multi-process support,
// you need to replace fork() calls with Windows process creation APIs
// For now, this will cause the code to run in single-process mode
inline int fork() {
    // Windows doesn't support fork()
    // Return a non-zero value so parent code path is taken
    // Child code path (fork() == 0) will not execute
    static int fake_pid = 1;
    return ++fake_pid;
}

// semaphore.h replacements
#include <windows.h>

typedef HANDLE sem_t;

inline int sem_init(sem_t* sem, int pshared, unsigned int value) {
    *sem = CreateSemaphore(NULL, value, LONG_MAX, NULL);
    return (*sem == NULL) ? -1 : 0;
}

inline int sem_destroy(sem_t* sem) {
    return CloseHandle(*sem) ? 0 : -1;
}

inline int sem_wait(sem_t* sem) {
    return (WaitForSingleObject(*sem, INFINITE) == WAIT_OBJECT_0) ? 0 : -1;
}

inline int sem_post(sem_t* sem) {
    return ReleaseSemaphore(*sem, 1, NULL) ? 0 : -1;
}

// fcntl.h replacements
#define O_RDONLY _O_RDONLY
#define O_WRONLY _O_WRONLY
#define O_RDWR _O_RDWR
#define O_CREAT _O_CREAT
#define O_TRUNC _O_TRUNC
#define O_APPEND _O_APPEND

// sys/mman.h replacements
#include <windows.h>

#define PROT_READ PAGE_READONLY
#define PROT_WRITE PAGE_READWRITE
#define MAP_SHARED 0
#define MAP_ANON 0
#define MAP_PRIVATE 0

inline void* mmap(void* addr, size_t len, int prot, int flags, int fd, off_t offset) {
    (void)addr; (void)prot; (void)flags; (void)fd; (void)offset;
    return VirtualAlloc(NULL, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}

inline int munmap(void* addr, size_t len) {
    return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
}

// dirent.h replacements
#include <windows.h>
#include <string>
#include <vector>

struct dirent {
    char d_name[260];
};

typedef struct {
    HANDLE hFind;
    WIN32_FIND_DATA findData;
    struct dirent current;
    bool first;
} DIR;

inline DIR* opendir(const char* path) {
    DIR* dir = new DIR;
    std::string searchPath = path;
    if (searchPath.back() != '\\' && searchPath.back() != '/') {
        searchPath += "\\";
    }
    searchPath += "*";
    dir->hFind = FindFirstFileA(searchPath.c_str(), &dir->findData);
    dir->first = true;
    if (dir->hFind == INVALID_HANDLE_VALUE) {
        delete dir;
        return nullptr;
    }
    return dir;
}

inline struct dirent* readdir(DIR* dir) {
    if (dir->first) {
        dir->first = false;
    } else {
        if (!FindNextFileA(dir->hFind, &dir->findData)) {
            return nullptr;
        }
    }
    strncpy_s(dir->current.d_name, dir->findData.cFileName, sizeof(dir->current.d_name) - 1);
    return &dir->current;
}

inline int closedir(DIR* dir) {
    if (dir->hFind != INVALID_HANDLE_VALUE) {
        FindClose(dir->hFind);
    }
    delete dir;
    return 0;
}

// sys/types.h - basic types already defined in Windows
typedef int pid_t;

#else
// Linux/Unix - include original headers
#include <unistd.h>
#include <semaphore.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <dirent.h>
#endif

#endif // WINDOWS_COMPAT_H

