# 09 原始碼證據摘錄（f32a0c8，行號為檔案實際行號）

由 `sed -n` 直接擷取，未改寫。完整脈絡請看原檔。

## V1 注意力：每頭每 tile 同步兩次、softmax 在 CPU

`nc_pixtral_forward.mm:29-64`

```
   29          auto dispatch=[&](MPSMatrix* a,MPSMatrix* b,MPSMatrix* c,bool tr,uint32_t m,uint32_t n,uint32_t inner,float scale) {
   30              auto mul=[[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:tr
   31                  resultRows:m resultColumns:n interiorColumns:inner alpha:scale beta:0.0];
   32              auto cb=[queue commandBuffer];
   33              if(!mul||!cb||!a||!b||!c){err="Pixtral attention command setup failed";return false;}
   34              [mul encodeToCommandBuffer:cb leftMatrix:a rightMatrix:b resultMatrix:c];
   35              [cb commit];[cb waitUntilCompleted];
   36              if(cb.status!=MTLCommandBufferStatusCompleted){err="Pixtral attention Metal command failed";return false;}
   37              return true;
   38          };
   39          for(uint32_t h=0;h<heads;++h) {
   40              for(uint32_t i=0;i<N;++i) {
   41                  const size_t s=size_t(i)*H+h*hd,d=size_t(i)*hd;
   42                  std::memcpy(static_cast<float*>(qb.contents)+d,q.data()+s,hd*4);
   43                  std::memcpy(static_cast<float*>(kb.contents)+d,k.data()+s,hd*4);
   44                  std::memcpy(static_cast<float*>(vb.contents)+d,v.data()+s,hd*4);
   45              }
   46              auto km=[[MPSMatrix alloc] initWithBuffer:kb descriptor:desc(N,hd)];
   47              auto vm=[[MPSMatrix alloc] initWithBuffer:vb descriptor:desc(N,hd)];
   48              for(uint32_t p=0;p<N;p+=tile) {
   49                  if(stopped&&stopped()){err="stopped";return false;}
   50                  @autoreleasepool {
   51                      const uint32_t m=std::min(tile,N-p);
   52                      auto qm=[[MPSMatrix alloc] initWithBuffer:qb offset:size_t(p)*hd*4 descriptor:desc(m,hd)];
   53                      auto sm=[[MPSMatrix alloc] initWithBuffer:scores descriptor:desc(m,N)];
   54                      auto om=[[MPSMatrix alloc] initWithBuffer:ob descriptor:desc(m,hd)];
   55                      if(!dispatch(qm,km,sm,true,m,N,hd,1/std::sqrt(float(hd))))return false;
   56                      auto* sc=static_cast<float*>(scores.contents);
   57                      for(uint32_t r=0;r<m;++r) {
   58                          auto* row=sc+size_t(r)*N;
   59                          float mx=-INFINITY;for(uint32_t c=0;c<N;++c){if(!std::isfinite(row[c])){err="Pixtral nonfinite attention";return false;}mx=std::max(mx,row[c]);}
   60                          double total=0;for(uint32_t c=0;c<N;++c){row[c]=std::exp(row[c]-mx);total+=row[c];}
   61                          if(!(total>0)||!std::isfinite(total)){err="Pixtral invalid softmax";return false;}
   62                          for(uint32_t c=0;c<N;++c)row[c]/=float(total);
   63                      }
   64                      if(!dispatch(sm,vm,om,false,m,hd,N,1.0f))return false;
```

## V3 linear：逐 tile pread、CPU 展開、同步

`nc_pixtral_linear.mm:38-67`

```
   38              for(uint32_t n0=0;n0<p.n;n0+=p.tile_n) {
   39                  @autoreleasepool {
   40                      const uint32_t n=std::min(p.tile_n,p.n-n0);
   41                      const size_t elems=size_t(n)*p.k;
   42                      if(t->gguf_type==30) {
   43                          const size_t bytes=elems*2;
   44                          if(!source.header().read_slice(name,uint64_t(n0)*p.k*2,raw.data(),bytes,err)||
   45                              !nc_pixtral_expand_bf16_tile(std::span<const uint8_t>(raw.data(),bytes),
   46                               std::span<float>(static_cast<float*>(w.contents),elems)))return false;
   47                      }else if(!source.header().read_slice(name,uint64_t(n0)*p.k*4,w.contents,elems*4,err))return false;
   48                      MPSMatrixDescriptor* wd=[MPSMatrixDescriptor matrixDescriptorWithRows:n columns:p.k
   49                          rowBytes:size_t(p.k)*4 dataType:MPSDataTypeFloat32];
   50                      MPSMatrixDescriptor* yd=[MPSMatrixDescriptor matrixDescriptorWithRows:p.m columns:n
   51                          rowBytes:size_t(n)*4 dataType:MPSDataTypeFloat32];
   52                      MPSMatrix* wm=[[MPSMatrix alloc] initWithBuffer:w descriptor:wd];
   53                      MPSMatrix* ym=[[MPSMatrix alloc] initWithBuffer:y descriptor:yd];
   54                      MPSMatrixMultiplication* mul=[[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES
   55                          resultRows:p.m resultColumns:n interiorColumns:p.k alpha:1.0 beta:0.0];
   56                      auto cb=[queue commandBuffer];
   57                      if(!cb||!mul||!am||!wm||!ym){err="Pixtral linear MPS dispatch setup failed";return false;}
   58                      [mul encodeToCommandBuffer:cb leftMatrix:am rightMatrix:wm resultMatrix:ym];
   59                      [cb commit];[cb waitUntilCompleted];
   60                      if(cb.status!=MTLCommandBufferStatusCompleted){err="Pixtral linear Metal command failed";return false;}
   61                      const auto* result=static_cast<const float*>(y.contents);
   62                      for(uint32_t r=0;r<p.m;++r) {
   63                          auto* dest=candidate.data()+size_t(r)*p.n+n0;
   64                          const auto* orig=result+size_t(r)*n;
   65                          for(uint32_t c=0;c<n;++c)if(!std::isfinite(orig[c])){err="Pixtral linear nonfinite result";return false;}
   66                          std::memcpy(dest,orig,size_t(n)*4);
   67                      }
```

## V4 SwiGLU 與殘差在 CPU

`nc_pixtral_forward.mm:131-139`

```
  131                      if(!attention(dev,queue,N,q,k,v,a,err,stopped)||!linear(bp+".attn_out.weight",a,N,p))return false;
  132                      for(size_t i=0;i<x.size();++i)x[i]+=p[i];
  133                      if(!source.header().read_tensor_f32(bp+".ln2.weight",norm,err))return false;
  134                      z=x;nc_mmproj_rmsnorm_inplace(z.data(),norm.data(),N,H,cfg.norm_eps);
  135                      if(!linear(bp+".ffn_gate.weight",z,N,gate)||!linear(bp+".ffn_up.weight",z,N,up))return false;
  136                      ff.resize(size_t(N)*F);
  137                      for(size_t i=0;i<ff.size();++i){const float t=gate[i];ff[i]=(t/(1+std::exp(-t)))*up[i];}
  138                      if(!linear(bp+".ffn_down.weight",ff,N,p))return false;
  139                      for(size_t i=0;i<x.size();++i)x[i]+=p[i];
```

## V2 Vision 租約取得

`nc_engine.mm:4171-4171`

```
 4171              if(vision_lease){image_lock=std::unique_lock<std::mutex>(*vision_lease,std::try_to_lock);if(!image_lock.owns_lock()){output("ERR shared vision staging is busy; retry later\n");continue;}}
```

## V2 Vision 租約釋放（prefill 之後）

`nc_engine.mm:4296-4296`

```
 4296          if(image_request){image_spans.clear();if(image_lock.owns_lock())image_lock.unlock();}
```

## S1 DMTP 回合：整包編碼後同步

`nc_engine.mm:3355-3364`

```
 3355      uint32_t run_spec_round(uint32_t Tc, uint32_t Lm, uint32_t pos, uint32_t max_k, int eos_id = 2) {
 3356          max_k = std::max(1u, std::min(max_k, 3u));
 3357          const bool adaptive = (max_k >= 2u && mtp_dcut > 0.0f && mtp_use_proxy && PROXY_CODES != nil);
 3358          if (!adaptive) {
 3359              run_cb([&]() {
 3360                  encode_mtp_flush_ctx();
 3361                  encode_restore_state();
 3362                  encode_mtp(Tc, Lm, HROWS, 0, true);
 3363                  encode_draft_head(HM, size_t(Tc - 1u) * 3072u * 4u, IDS, 1u, IDSM, 0u);
 3364                  for (uint32_t j = 2u; j <= max_k; ++j) {
```

## S1 run_cb：commit 後 waitUntilCompleted

`nc_engine.mm:3437-3456`

```
 3437      double run_cb(const std::function<void()>& f) {
 3438          @autoreleasepool {
 3439              cur_cb = [q commandBuffer];
 3440              E = new_encoder();
 3441              f();
 3442              [E endEncoding];
 3443              E = nil;
 3444              const double t0 = now_s();
 3445              [cur_cb commit];
 3446              [cur_cb waitUntilCompleted];
 3447              if ([cur_cb error]) {
 3448                  fprintf(stderr, "command buffer error: %s\n", [[[cur_cb error] localizedDescription] UTF8String]);
 3449                  exit(5);
 3450              }
 3451              trace_rid_fence(cur_cb);
 3452              prof_collect();
 3453              return now_s() - t0;
 3454          }
 3455      }
 3456  
```

## S2 只有 greedy 用 DMTP

`nc_engine.mm:4234-4236`

```
 4234          const bool use_spec = !image_request && spec_on && !spec_force_off && greedy && !prefill_only && max_new > 0 &&
 4235                                uint64_t(n) + uint64_t(max_new) + spec_k + 2 < uint64_t(ctx) &&
 4236                                (reused == 0 || (ss_.valid && ss_.next == reused));
```

## S2 取樣迴圈：同步單 token＋CPU 取樣

`nc_engine.mm:4430-4446`

```
 4430              const double td0 = now_s();
 4431              eng.rid_phase="decode_sampled";
 4432              Rng rng(sc.seed);
 4433              int tokn = sample_token((const float*)[eng.LOGITS contents], sc, rng);
 4434              for (;;) {
 4435                  output("T %d\n", tokn);
 4436                  fflush(stdout);
 4437                  ++made;
 4438                  if (tokn == eos_id) { finish = "stop"; break; }
 4439                  if (made >= max_new) { finish = "length"; break; }
 4440                  if (lq.take_stop()) { finish = "stopped"; break; }
 4441                  ((int*)[eng.IDS contents])[0] = tokn;
 4442                  eng.run(1, pos, 0, 1, true);
 4443                  cached.push_back(tokn);
 4444                  ++pos;
 4445                  tokn = sample_token((const float*)[eng.LOGITS contents], sc, rng);
 4446              }
```

## S2 sample_token：每 token 配置與 partial_sort

`nc_engine.mm:3973-3980`

```
 3973      }
 3974      const int ncand = (c.top_k > 0) ? std::min(c.top_k, 4096) : 2048;
 3975      std::vector<int> idx(V);
 3976      for (int i = 0; i < V; ++i) idx[i] = i;
 3977      std::partial_sort(idx.begin(), idx.begin() + ncand, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
 3978      const double lmax = lg[idx[0]];
 3979      std::vector<double> p(ncand);
 3980      double sum = 0.0;
```

## S3 proxy 基底詞表

`nc_engine.mm:2856-2873`

```
 2856              proxy_ctx_ids.assign(PROXY_CTX, -1);
 2857              std::vector<int32_t> base_toks;
 2858              base_toks.reserve(PROXY_BASE);
 2859              for (uint32_t i = 0; i < 32768u && base_toks.size() < PROXY_BASE; ++i) {
 2860                  const int32_t id = ids32k[i];
 2861                  if (id >= 0 && id < 5096 && !proxy_in_sub[size_t(id)]) {
 2862                      proxy_in_sub[size_t(id)] = 1u;
 2863                      base_toks.push_back(id);
 2864                  }
 2865              }
 2866              for (uint32_t i = 0; i < 32768u && base_toks.size() < PROXY_BASE; ++i) {
 2867                  const int32_t id = ids32k[i];
 2868                  if (id >= 0 && id < 262144 && !proxy_in_sub[size_t(id)]) {
 2869                      proxy_in_sub[size_t(id)] = 1u;
 2870                      base_toks.push_back(id);
 2871                  }
 2872              }
 2873              while (base_toks.size() < PROXY_BASE) base_toks.push_back(-1);
```

## D1 top-k：每 query 一個 threadgroup、4 輪 radix

`nc_kernels.metal:1414-1432`

```
 1414  kernel void nc_dsa_topk(device const float* scores [[buffer(0)]], device int* sel [[buffer(1)]],
 1415                          constant uint& pos0 [[buffer(2)]], constant uint& q0 [[buffer(3)]],
 1416                          constant uint& nstride [[buffer(4)]], uint q [[threadgroup_position_in_grid]],
 1417                          uint tid [[thread_index_in_threadgroup]]) {
 1418      threadgroup atomic_uint hist[256];
 1419      threadgroup uint shared_thr[4];
 1420      threadgroup uint sg_tot[32];
 1421      const uint gq = q0 + q;
 1422      const uint n = pos0 + gq + 1u;
 1423      device const float* sc = scores + ulong(q) * nstride;
 1424      const uint K = min(2048u, n);
 1425      uint prefix = 0u;      // selected high bits of the k-th key
 1426      uint prefix_mask = 0u;
 1427      uint remaining = K;    // how many of the top-K are still to be found among keys matching the prefix
 1428      for (int pass = 0; pass < 4; ++pass) {
 1429          const uint shift = 24u - 8u * uint(pass);
 1430          if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
 1431          threadgroup_barrier(mem_flags::mem_threadgroup);
 1432          for (uint j = tid; j < n; j += 1024u) {
```

## D1 壓縮階段：每執行緒讀連續一段（非合併）

`nc_kernels.metal:1465-1474`

```
 1465          const uint key = nc_f2key(sc[j]);
 1466          gt_count += key > prefix;
 1467          eq_count += key == prefix;
 1468      }
 1469      const uint eq_inc = nc_tg_scan_inc_1024(eq_count, sg_tot, tid);
 1470      uint eq_before = eq_inc - eq_count;
 1471      const uint eq_take = min(eq_count, eq_before < eq_slots ? eq_slots - eq_before : 0u);
 1472      const uint take_count = gt_count + eq_take;
 1473      threadgroup_barrier(mem_flags::mem_threadgroup);
 1474      const uint take_inc = nc_tg_scan_inc_1024(take_count, sg_tot, tid);
```

## M2 子槽新 queue（未加 residency set）

`nc_engine.mm:3582-3586`

```
 3582          auto& s = *child;
 3583          s.weight_owner = this;
 3584          s.dev = dev; s.lib = lib; s.q4_kv_lib = q4_kv_lib; s.dsa_kv_q4 = dsa_kv_q4;
 3585          s.q = [dev newCommandQueue];
 3586          if (!s.q) { err = "slot command queue allocation failed"; return {}; }
```

## M2 owner 才把 residency set 加到 queue

`nc_engine.mm:1064-1068`

```
 1064          if (resset) {
 1065              [resset commit];
 1066              [resset requestResidency];
 1067              [q addResidencySet:resset];
 1068          }
```

## K3 每個 encoder 對全部專家 chunk useResource

`nc_engine.mm:1271-1279`

```
 1271      void mark_sec4_used(id<MTLComputeCommandEncoder> enc) {
 1272          if (!enc) return;
 1273          for (id<MTLBuffer> b : sec4_chunks) [enc useResource:b usage:MTLResourceUsageRead];
 1274          for (id<MTLBuffer> b : mtp.sec4_chunks) [enc useResource:b usage:MTLResourceUsageRead];
 1275      }
 1276      id<MTLComputeCommandEncoder> new_encoder() {
 1277          id<MTLComputeCommandEncoder> enc = conc ? [cur_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cur_cb computeCommandEncoder];
 1278          mark_sec4_used(enc);
 1279          return enc;
```

## S5 verify 每列寫 GDP 歷史

`nc_kernels.metal:2531-2539`

```
 2531              const float ssq = simd_sum(vpost * vpost);
 2532              if (lane == 0u) psum[sg] = ssq;
 2533          }
 2534          threadgroup_barrier(mem_flags::mem_threadgroup);
 2535          if (tid < 64u) {
 2536              const float r = 1.0f / sqrt((psum[0] + psum[1]) * (1.0f / 64.0f) + 1e-5f);
 2537              U[ulong(t) * 1536 + h * 64 + tid] = vpost * r * onorm[h * 64 + tid];
 2538          }
 2539          if (hflag) {  // state after token t (speculative verification rolls back to one of these)
```
