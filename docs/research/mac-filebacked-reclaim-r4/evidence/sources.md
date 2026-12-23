# R4 原始碼與文件來源

擷取時間 2026-12-23（UTC）。Apple 原始碼來自 GitHub `apple-oss-distributions` 的 main 分支；行號以下列 SHA-256 的檔案為準。

| 檔案 | SHA-256 | 引用行 |
|---|---|---|
| xnu/osfmk/vm/vm_pageout.c | 1813c4ef67459a6d2e89513cd2bec6e2b6b500f9f677919c7cc929077d272922 | 227, 2211–2246, 2600–2700, 5275–5281 |
| xnu/osfmk/vm/vm_map.c | 25e61323f40fa0d5dc3da5b01f8eb2e1dc78f5338b41a7a43e7d86ad04cae039 | 16749–16755, 21134–21168, 21333–21440 |
| xnu/bsd/kern/kern_mman.c | 6a48f2aabb0c9f71835db0a6ef2c4c3853444665d19a439b510181e943068394 | 1031–1094 |
| xnu/osfmk/vm/memory_object.c | a30fa0256a51a7ec85c6a12f4d261cd9285602631265dc4fc016a4bc2503dbc4 | 164–268, 409–450 |
| xnu/osfmk/vm/vm_page.h | 88aa4faa96905f0680213eaefff297e9b4acf80a8f764770ca9b9454f3af1245 | 1528–1529 |
| xnu/osfmk/kern/host.c | a935841c1b49e830c0baa99316e93a6c2004aa7ff65b56790f6a1efacf461198 | 808–872 |
| xnu/bsd/vfs/vfs_syscalls.c | b30d68fb85f34b864b5e71e3127541c2674e0fb52e59d6ee072c8b0ecbb46a4f | 14556–14595 |
| xnu/bsd/sys/mman.h | fdc2974ec19f68ef6cf8afd6f49652b3fa7d557c887fe860ba693c3dbd3fa18e | 189–236 |
| xnu/config/MASTER.arm64.MacOSX | bd459e18d8c68a29dc4eb7cfe2f4a5231dd4149579b91a9a43b1e169cd5017e2 | 89（VM_BASE 無 jetsam） |
| xnu/config/MASTER.arm64 | f682553189dfe4c93caa4813a45aaa9e206e03e6965c0b229d3050432c033f27 | 69（iOS VM_BASE 有 jetsam，對照用） |
| system_cmds/vm_stat/vm_stat.c | 62980e37ef86e48132e91395b67a5569eb703d3d4e28de5c0cfffea91a7e92eb | 132, 144–145 |
| system_cmds/purge/purge.c | 9ddf1b701364987fe617ab8fe7203f52a2436daafbf73a518ff7196f2ceee14c | 全檔（呼叫 vfs_purge） |
| hoytech/vmtouch/vmtouch.c | c3af27b130e7640de55563ad92eb4a88e4f4a3479f9fb4fcaa40bbc850af7738 | 592–596 |

官方文件：

- [About the Virtual Memory System（Apple Developer Archive）](https://developer.apple.com/library/ios/documentation/Performance/Conceptual/ManagingMemory/Articles/AboutMemory.html)：active／inactive／free 佇列；未修改、未 wire 的 inactive 頁直接被收走並斷開映射；vnode pager。
- [memory_pressure(1)](https://keith.github.io/xcode-man-pages/memory_pressure.1.html)：`-l`、`-S`、`-p` 的行為。
- [purge(8)](https://www.manpagez.com/man/8/purge)：「approximate initial boot conditions with a cold disk buffer cache」。

專案內部證據（沿用，不重做）：

- liuxb99/strata `engine/metal/src/mtl_rt.mm`（main 388b556）：keep-alive 與 bytesNoCopy 包裝。
- liuxb99/strata `docs/evidence/MAC_STRATA_H3_COEXISTENCE_20261222.md`（branch research/mac-strata-h3-coexistence-20261222）：Strata vmmap、resident 模式。
- liuxb99/ai-movies-go `docs/rd/MAC-H3-R22-WIRED-CACHE-ATTRIBUTION.zh-en.md`、`cmd/director-run/native_video_capacity*.go`（branch research/director-private-owner-witness）：R22 實測與 Director 准入閘。
- liuxb99/strata `terminal/serve/server_parts/mac_memory_ledger.py`（main 與 research/monitor-r3-owner-status）：Monitor 的 `fileBackedAssessment` 欄位。
