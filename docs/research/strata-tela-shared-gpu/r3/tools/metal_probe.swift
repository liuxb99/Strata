// R3 G3.1 — Metal 限額探針（唯讀，不配置任何大 buffer、不送 command buffer）
// Read-only Metal limits probe. Allocates nothing large and submits no GPU work.
//
// Build/run on the Mac (Xcode CLT):  swiftc -O metal_probe.swift -o metal_probe && ./metal_probe
// Note: currentAllocatedSize is THIS process only (~0 here). Metal exposes no API that reads
// another process's allocations; use `footprint` / ioreg for other processes.
import Foundation
import Metal

let gib = Double(1 << 30)
func g(_ v: UInt64) -> String { String(format: "%.3f GiB", Double(v) / gib) }

guard let dev = MTLCreateSystemDefaultDevice() else {
    print("METAL_PROBE error=no_default_device"); exit(2)
}
let ram = ProcessInfo.processInfo.physicalMemory
let rec = dev.recommendedMaxWorkingSetSize
print("METAL_PROBE device=\(dev.name)")
print("METAL_PROBE physical_memory=\(ram) (\(g(ram)))")
print("METAL_PROBE recommendedMaxWorkingSetSize=\(rec) (\(g(rec))) ratio_of_ram=\(String(format: "%.4f", Double(rec) / Double(ram)))")
print("METAL_PROBE currentAllocatedSize_this_process=\(dev.currentAllocatedSize)")
print("METAL_PROBE maxBufferLength=\(dev.maxBufferLength) (\(g(UInt64(dev.maxBufferLength))))")
print("METAL_PROBE hasUnifiedMemory=\(dev.hasUnifiedMemory)")
print("METAL_PROBE maxTransferRate=\(dev.maxTransferRate)")
if #available(macOS 13.0, *) {
    print("METAL_PROBE supports_apple9=\(dev.supportsFamily(.apple9))")
}
// Heap sizing hint (pure query, no allocation): what Metal would round a 1 GiB private/shared heap to.
let sa = dev.heapBufferSizeAndAlign(length: 1 << 30, options: .storageModeShared)
print("METAL_PROBE heapBufferSizeAndAlign(1GiB,shared) size=\(sa.size) align=\(sa.align)")
