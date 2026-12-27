/* fbr_common.h — shared helpers for the R4 file-backed reclaim tools (macOS only).
 * Read-only helpers: host VM counters, sysctls, process mapping/open-file scan.
 * Nothing here changes memory state. */
#ifndef FBR_COMMON_H
#define FBR_COMMON_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <libproc.h>
#include <sys/proc_info.h>
#include <signal.h>
#include <pwd.h>
#include <unistd.h>
#include <sys/time.h>
#include <fcntl.h>

#define FBR_FWRITE 0x0002 /* kernel FWRITE bit as reported in proc_fileinfo.fi_openflags */

typedef struct {
    uint64_t page, total, free, speculative, active, inactive, wired, external, internal,
             compressor, purgeable, throttled, swapouts, swapins, pageins, compressions,
             decompressions, pageable_external_sysctl, swap_used,
             filecache_min, /* vm.vm_page_filecache_min (pages): file cache macOS keeps before it compresses anonymous memory */
             iogpu_wired_limit_mb; /* iogpu.wired_limit_mb (0 = the default limit) */
    int pressure; /* kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical, -1 unknown */
    int ok;
    int swap_usage_ok;
} fbr_vm_t;

static inline double fbr_now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static inline int fbr_sysctl_u64(const char *name, uint64_t *out) {
    uint64_t v64 = 0; uint32_t v32 = 0; size_t len = sizeof v64;
    if (sysctlbyname(name, &v64, &len, NULL, 0) == 0) {
        if (len == sizeof v64) { *out = v64; return 0; }
        if (len == sizeof v32) { memcpy(&v32, &v64, sizeof v32); *out = v32; return 0; }
    }
    return -1;
}

static inline void fbr_read_vm(fbr_vm_t *v) {
    memset(v, 0, sizeof *v); v->pressure = -1;
    vm_size_t ps = 0; host_page_size(mach_host_self(), &ps); v->page = ps;
    fbr_sysctl_u64("hw.memsize", &v->total);
    vm_statistics64_data_t s; mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&s, &cnt) == KERN_SUCCESS) {
        /* host.c: free_count = vm_page_free_count + speculative; vm_stat prints free - speculative. */
        v->speculative = s.speculative_count;
        v->free = s.free_count >= s.speculative_count ? s.free_count - s.speculative_count : 0;
        v->active = s.active_count; v->inactive = s.inactive_count; v->wired = s.wire_count;
        v->external = s.external_page_count; v->internal = s.internal_page_count;
        v->compressor = s.compressor_page_count; v->purgeable = s.purgeable_count;
        v->throttled = s.throttled_count; v->swapouts = s.swapouts; v->swapins = s.swapins;
        v->pageins = s.pageins; v->compressions = s.compressions; v->decompressions = s.decompressions;
        v->ok = 1;
    }
    uint64_t pl = 0;
    if (fbr_sysctl_u64("kern.memorystatus_vm_pressure_level", &pl) == 0) v->pressure = (int)pl;
    fbr_sysctl_u64("vm.page_pageable_external_count", &v->pageable_external_sysctl);
    fbr_sysctl_u64("vm.vm_page_filecache_min", &v->filecache_min);
    fbr_sysctl_u64("iogpu.wired_limit_mb", &v->iogpu_wired_limit_mb);
    struct xsw_usage sw; size_t swl = sizeof sw;
    if (sysctlbyname("vm.swapusage", &sw, &swl, NULL, 0) == 0) { v->swap_used = sw.xsu_used; v->swap_usage_ok = 1; }
}

static inline void fbr_print_vm_json(FILE *f, const char *tag, const fbr_vm_t *v) {
    double G = 1073741824.0, p = (double)v->page;
    fprintf(f, "{\"type\":\"vm\",\"tag\":\"%s\",\"ok\":%d,\"page\":%llu,\"total_gib\":%.3f,"
        "\"strict_free_gib\":%.3f,\"speculative_gib\":%.3f,\"file_backed_gib\":%.3f,\"anonymous_gib\":%.3f,"
        "\"wired_gib\":%.3f,\"compressor_gib\":%.3f,\"purgeable_gib\":%.3f,\"active_gib\":%.3f,\"inactive_gib\":%.3f,"
        "\"swap_used_gib\":%.3f,\"swapouts\":%llu,\"swapins\":%llu,\"compressions\":%llu,\"pageins\":%llu,"
        "\"pressure\":%d,\"strict_free_pages\":%llu,\"speculative_pages\":%llu,\"purgeable_pages\":%llu,"
        "\"file_backed_pages\":%llu,\"anonymous_pages\":%llu,\"wired_pages\":%llu,\"compressor_pages\":%llu,"
        "\"inactive_pages\":%llu,\"filecache_min_pages\":%llu,\"iogpu_wired_limit_mb\":%llu,\"swap_used_bytes\":%llu,\"swap_usage_ok\":%d}\n",
        tag, v->ok, (unsigned long long)v->page, v->total / G, v->free * p / G, v->speculative * p / G,
        v->external * p / G, v->internal * p / G, v->wired * p / G, v->compressor * p / G,
        v->purgeable * p / G, v->active * p / G, v->inactive * p / G, v->swap_used / G,
        (unsigned long long)v->swapouts, (unsigned long long)v->swapins,
        (unsigned long long)v->compressions, (unsigned long long)v->pageins, v->pressure,
        (unsigned long long)v->free, (unsigned long long)v->speculative, (unsigned long long)v->purgeable,
        (unsigned long long)v->external, (unsigned long long)v->internal, (unsigned long long)v->wired,
        (unsigned long long)v->compressor, (unsigned long long)v->inactive, (unsigned long long)v->filecache_min,
        (unsigned long long)v->iogpu_wired_limit_mb, (unsigned long long)v->swap_used, v->swap_usage_ok);
}

/* ---- process scan: which (dev,ino) are mapped or open-for-write, by whom ---- */
typedef struct { uint32_t dev; uint64_t ino; int pid; int write_open; int mapped;
                 uint64_t region_resident_pages; uint64_t region_cow_pages; uint32_t obj_id; char name[64]; } fbr_use_t;
typedef struct { fbr_use_t *v; size_t n, cap; int pids_total, pids_denied; } fbr_uses_t;

static inline void fbr_uses_push(fbr_uses_t *u, fbr_use_t x) {
    if (u->n == u->cap) { u->cap = u->cap ? u->cap * 2 : 4096; u->v = realloc(u->v, u->cap * sizeof *u->v); if (!u->v) abort(); }
    u->v[u->n++] = x;
}

static inline int fbr_use_cmp(const void *a, const void *b) {
    const fbr_use_t *x = a, *y = b;
    if (x->dev != y->dev) return x->dev < y->dev ? -1 : 1;
    if (x->ino != y->ino) return x->ino < y->ino ? -1 : 1;
    return x->pid - y->pid;
}

/* R2 census: resident pages of anonymous (not file-backed) regions, one row per region; the census groups them by
 * VM object (obj_id, the same object mapped by several processes is counted once) and by user tag.  NULL (the default,
 * and always in fbr_evict) keeps nothing. */
typedef struct { uint32_t obj_id, tag; uint64_t pages; } fbr_anon_t;
typedef struct { fbr_anon_t *v; size_t n, cap; } fbr_anons_t;
static fbr_anons_t *fbr_anon_sink;

/* Scans every readable pid. Regions: PROC_PIDREGIONPATHINFO (vnode-backed only kept).
 * Open files: PROC_PIDLISTFDS + PROC_PIDFDVNODEPATHINFO. Read-only; no task suspension. */
static inline void fbr_scan_processes(fbr_uses_t *u, double budget_s) {
    double t0 = fbr_now();
    int cap = proc_listallpids(NULL, 0); if (cap <= 0) return;
    cap += 64; int *pids = calloc((size_t)cap, sizeof(int));
    int n = proc_listallpids(pids, cap * (int)sizeof(int));
    for (int i = 0; i < n; i++) {
        int pid = pids[i]; if (pid <= 0) continue;
        u->pids_total++;
        char name[64] = {0}; proc_name(pid, name, sizeof name);
        uint64_t addr = 0; int any = 0;
        struct proc_regionwithpathinfo rp;
        for (int guard = 0; guard < 1000000; guard++) {
            if (fbr_now() - t0 > budget_s) break;
            memset(&rp, 0, sizeof rp);
            int r = proc_pidinfo(pid, PROC_PIDREGIONPATHINFO, addr, &rp, sizeof rp);
            if (r != (int)sizeof rp) { if (!any && errno == EPERM) u->pids_denied++; break; }
            any = 1;
            if (rp.prp_vip.vip_path[0]) {
                fbr_use_t x = {0}; x.dev = rp.prp_vip.vip_vi.vi_stat.vst_dev; x.ino = rp.prp_vip.vip_vi.vi_stat.vst_ino;
                x.pid = pid; x.mapped = 1; x.region_resident_pages = rp.prp_prinfo.pri_pages_resident;
                x.region_cow_pages = rp.prp_prinfo.pri_pages_shared_now_private; x.obj_id = rp.prp_prinfo.pri_obj_id;
                strncpy(x.name, name, sizeof x.name - 1); fbr_uses_push(u, x);
            } else if (fbr_anon_sink && rp.prp_prinfo.pri_pages_resident && !(rp.prp_prinfo.pri_flags & PROC_REGION_SUBMAP)) {
                fbr_anons_t *a = fbr_anon_sink;
                if (a->n == a->cap) { a->cap = a->cap ? a->cap * 2 : 16384; a->v = realloc(a->v, a->cap * sizeof *a->v); if (!a->v) abort(); }
                a->v[a->n].obj_id = rp.prp_prinfo.pri_obj_id; a->v[a->n].tag = rp.prp_prinfo.pri_user_tag;
                a->v[a->n].pages = rp.prp_prinfo.pri_pages_resident; a->n++;
            }
            uint64_t next = rp.prp_prinfo.pri_address + rp.prp_prinfo.pri_size;
            if (next <= addr) break; addr = next;
        }
        int fdbytes = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, NULL, 0);
        if (fdbytes > 0) {
            struct proc_fdinfo *fds = malloc((size_t)fdbytes);
            fdbytes = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, fds, fdbytes);
            int nfd = fdbytes > 0 ? fdbytes / (int)sizeof *fds : 0;
            for (int k = 0; k < nfd; k++) {
                if (fds[k].proc_fdtype != PROX_FDTYPE_VNODE) continue;
                struct vnode_fdinfowithpath vi;
                if (proc_pidfdinfo(pid, fds[k].proc_fd, PROC_PIDFDVNODEPATHINFO, &vi, sizeof vi) != (int)sizeof vi) continue;
                fbr_use_t x = {0}; x.dev = vi.pvip.vip_vi.vi_stat.vst_dev; x.ino = vi.pvip.vip_vi.vi_stat.vst_ino;
                x.pid = pid; x.write_open = (vi.pfi.fi_openflags & FBR_FWRITE) != 0;
                strncpy(x.name, name, sizeof x.name - 1); fbr_uses_push(u, x);
            }
            free(fds);
        }
    }
    free(pids);
    if (u->n) qsort(u->v, u->n, sizeof *u->v, fbr_use_cmp);
}

/* first index with (dev,ino) or -1 */
static inline long fbr_uses_find(const fbr_uses_t *u, uint32_t dev, uint64_t ino) {
    size_t lo = 0, hi = u->n;
    while (lo < hi) { size_t m = (lo + hi) / 2; const fbr_use_t *x = &u->v[m];
        if (x->dev < dev || (x->dev == dev && x->ino < ino)) lo = m + 1; else hi = m; }
    if (lo < u->n && u->v[lo].dev == dev && u->v[lo].ino == ino) return (long)lo;
    return -1;
}

/* Hard exclusions: system/sealed volumes, VM swap, dyld cache. Never evicted, never counted as candidates. */
static inline int fbr_path_excluded(const char *p) {
    static const char *pre[] = { "/System/", "/usr/", "/bin/", "/sbin/", "/Library/Apple/", "/private/var/vm/",
        "/System/Volumes/VM/", "/System/Volumes/Preboot/", "/private/var/db/dyld/", "/dev/", NULL };
    for (int i = 0; pre[i]; i++) if (strncmp(p, pre[i], strlen(pre[i])) == 0) return 1;
    return 0;
}

/* Privacy-protected (TCC) locations under the home folder. Opening a file there from a background process can block
 * in open() while macOS waits on a privacy decision (seen on the Mac Studio 2026-12-23: ~/Music library db-shm).
 * These are never opened, never measured, never candidates. */
static inline const char *fbr_real_home(void) {
    /* The service may run with HOME pointing elsewhere (Strata's candidate/home), so the account's home comes from
     * the password database, not from $HOME. */
    static char home[1024];
    if (!home[0]) {
        struct passwd *pw = getpwuid(getuid());
        const char *h = pw && pw->pw_dir ? pw->pw_dir : getenv("HOME");
        if (h) strncpy(home, h, sizeof home - 1);
    }
    return home;
}

static inline int fbr_path_private(const char *p) {
    const char *home = fbr_real_home();
    if (!home || !*home) return 0;
    size_t hl = strlen(home);
    if (strncmp(p, home, hl) != 0 || p[hl] != '/') return 0;
    char r[4096];
    snprintf(r, sizeof r, "%s/", p + hl + 1);   /* trailing slash so a directory matches its own prefix */
    static const char *pre[] = { "Music/", "Pictures/", "Desktop/", "Documents/", "Downloads/", "Movies/TV/",
        "Library/Mail/", "Library/Messages/", "Library/Safari/", "Library/Calendars/", "Library/Photos/",
        "Library/Containers/", "Library/Group Containers/", "Library/Application Support/AddressBook/",
        "Library/Application Support/CallHistory", "Library/Application Support/com.apple.TCC/", "Library/Biome/",
        "Library/Mobile Documents/", "Library/CloudStorage/", "Library/Cookies/", "Library/HomeKit/",
        "Library/IdentityServices/", "Library/Metadata/", "Library/Reminders/", "Library/Suggestions/",
        "Library/Accounts/", "Library/Sharing/", "Library/Trial/", NULL };
    for (int i = 0; pre[i]; i++) if (strncmp(r, pre[i], strlen(pre[i])) == 0) return 1;
    return 0;
}

/* open() with a wall-clock limit: SIGALRM without SA_RESTART makes a blocked open() return EINTR.
 * Returns -1 with errno ETIMEDOUT when the limit passed. */
static void fbr_alarm_noop(int sig) { (void)sig; }
static inline int fbr_open_timed(const char *path, int flags, int timeout_ms) {
    struct sigaction sa, old; memset(&sa, 0, sizeof sa); sa.sa_handler = fbr_alarm_noop; sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* no SA_RESTART */
    sigaction(SIGALRM, &sa, &old);
    struct itimerval it; memset(&it, 0, sizeof it);
    it.it_value.tv_sec = timeout_ms / 1000; it.it_value.tv_usec = (timeout_ms % 1000) * 1000;
    setitimer(ITIMER_REAL, &it, NULL);
    int fd = open(path, flags);
    int e = errno;
    memset(&it, 0, sizeof it); setitimer(ITIMER_REAL, &it, NULL);
    sigaction(SIGALRM, &old, NULL);
    if (fd < 0 && e == EINTR) { errno = ETIMEDOUT; return -1; }
    errno = e; return fd;
}
#endif
