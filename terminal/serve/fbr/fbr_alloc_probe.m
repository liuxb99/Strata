/* fbr_alloc_probe.m — R5: can a GPU job get its memory now?  Allocates Metal buffers (shared storage, the kind a
 * video engine on Apple silicon uses) in steps up to a target, writes every page of each step, and stops at the first
 * of: the target, an allocation that fails, memory pressure above normal, any swap-out, or free + speculative below a
 * floor.  Then it frees everything and prints JSON lines: one per step (bytes, ms) and an end line with the allocated
 * share of the target ("allocation success").  It is a measurement for the Reclaim acceptance (fbr_h3_measure.py):
 * run it only when asked, it really takes the memory for a few seconds.
 * Build (macOS): clang -O2 -fobjc-arc -framework Metal -framework Foundation -o fbr_alloc_probe fbr_alloc_probe.m
 * Usage: fbr_alloc_probe --target-gib N [--step-gib 1] [--keep-free-gib 8] [--hold-s 0] [--tag T] */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "fbr_common.h"

int main(int argc, char **argv) {
    @autoreleasepool {
        double target = 0, step = 1, keep = 8, hold = 0; const char *tag = "probe";
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--target-gib") && i + 1 < argc) target = atof(argv[++i]);
            else if (!strcmp(argv[i], "--step-gib") && i + 1 < argc) step = atof(argv[++i]);
            else if (!strcmp(argv[i], "--keep-free-gib") && i + 1 < argc) keep = atof(argv[++i]);
            else if (!strcmp(argv[i], "--hold-s") && i + 1 < argc) hold = atof(argv[++i]);
            else if (!strcmp(argv[i], "--tag") && i + 1 < argc) tag = argv[++i];
            else { fprintf(stderr, "usage: %s --target-gib N [--step-gib 1] [--keep-free-gib 8] [--hold-s 0] [--tag T]\n", argv[0]); return 2; }
        }
        if (geteuid() == 0) { fprintf(stderr, "fbr_alloc_probe: refusing to run as root\n"); return 2; }
        if (!(target > 0) || !(step > 0) || step > 8 || target > 96) { fprintf(stderr, "fbr_alloc_probe: target 0-96 GiB, step 0-8 GiB\n"); return 2; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "fbr_alloc_probe: no Metal device\n"); return 1; }
        const double G = 1073741824.0;
        fbr_vm_t v0; fbr_read_vm(&v0); fbr_print_vm_json(stdout, "alloc_before", &v0);
        NSMutableArray<id<MTLBuffer>> *held = [NSMutableArray new];
        uint64_t got = 0, want = (uint64_t)(target * G), sz = (uint64_t)(step * G);
        const char *stop = "TARGET_REACHED";
        double t0 = fbr_now(), worst_ms = 0;
        while (got < want) {
            fbr_vm_t v; fbr_read_vm(&v);
            double avail = (double)(v.free + v.speculative) * (double)v.page;
            if (v.pressure != 1) { stop = "STOP_PRESSURE"; break; }
            if (v.swapouts > v0.swapouts) { stop = "STOP_SWAPOUT"; break; }
            uint64_t n = want - got < sz ? want - got : sz;
            if (avail - (double)n < keep * G) { stop = "STOP_KEEP_FREE"; break; }
            double ts = fbr_now();
            id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)n options:MTLResourceStorageModeShared];
            if (!b) { stop = "ALLOC_FAILED"; break; }
            memset([b contents], 0x5a, (size_t)n);          /* every page really taken */
            double ms = (fbr_now() - ts) * 1000.0; if (ms > worst_ms) worst_ms = ms;
            [held addObject:b]; got += n;
            printf("{\"type\":\"alloc_step\",\"tag\":\"%s\",\"bytes\":%llu,\"total_bytes\":%llu,\"ms\":%.1f,\"device_allocated\":%llu}\n",
                   tag, (unsigned long long)n, (unsigned long long)got, ms, (unsigned long long)[dev currentAllocatedSize]);
            fflush(stdout);
        }
        fbr_vm_t v1; fbr_read_vm(&v1); fbr_print_vm_json(stdout, "alloc_peak", &v1);
        if (hold > 0) usleep((useconds_t)(hold * 1e6));
        [held removeAllObjects];
        held = nil;
        usleep(500000);
        fbr_vm_t v2; fbr_read_vm(&v2); fbr_print_vm_json(stdout, "alloc_after", &v2);
        printf("{\"type\":\"alloc_end\",\"tag\":\"%s\",\"stop\":\"%s\",\"target_bytes\":%llu,\"allocated_bytes\":%llu,"
               "\"success_share\":%.4f,\"elapsed_s\":%.2f,\"worst_step_ms\":%.1f,\"swapouts_delta\":%lld,\"pressure_peak\":%d}\n",
               tag, stop, (unsigned long long)want, (unsigned long long)got, want ? (double)got / (double)want : 0.0,
               fbr_now() - t0, worst_ms, (long long)(v1.swapouts - v0.swapouts), v1.pressure);
        return strcmp(stop, "TARGET_REACHED") == 0 ? 0 : 3;
    }
}
