# CORTEX DDS transport — profile and tuning notes

Status: **MEASURED** (2026-12-11). These are notes for tuning the real CORTEX (`robocomp/cortex`) and the media plane in
`robocomp/active_inference`. They live on `pbustos/active_inference` because that is the repository this session
can write. Nothing here has been applied to either upstream repository.

Paths are relative to `robocomp/cortex` unless stated.

---

## 0. Summary

- At robot rates (tens to 100 Hz per agent) the DSR graph plane costs about **4 % of a core per agent**, with
  **~0.2 ms p50 / <0.5 ms p99** latency over Fast-DDS shared memory. It is not a bottleneck at those rates.
- **Fast-DDS accounts for 70–80 % of each agent's CPU time.** Most of that is thread wake-ups and RTPS bookkeeping
  (reliability timers, the async publish thread, Boost.Interprocess semaphores), **not data movement**.
- Each graph delta crosses 3–4 threads: writer → `dds.asyn` → SHM port → reader `dds.shm` → Qt main thread.
- **Shared memory is only about 25 % cheaper than loopback UDP**, because the RTPS layers above the transport are the same.
- **The graph plane cannot use zero copy.** Its CRDT types are variable-size. **The media plane is built for zero copy**
  but has it off by default, for a reason that is now out of date (§5).
- **Two cheap tunings** are in §3, plus one **hang to investigate** (§4).

## 1. Method

- CORTEX `development` at `54c6508`, built RelWithDebInfo against Fast-DDS 3.6.3 / Fast-CDR 2.5.0, on a 4-vCPU cloud VM.
- **One process per agent.** The repo's `benchmarks/` fixture runs all agents in one process, where Fast-DDS
  delivers intraprocess, so the SHM transport is never exercised. Its multi-agent numbers do not describe a real
  deployment.
- Driver (scratch, not committed): each agent owns 5 nodes and updates them round-robin at R Hz with
  `timestamp_alivetime` (CLOCK_MONOTONIC) + `laser_dists` (N floats). Latency is measured from the writer's
  `update_node` to the reader's `update_node_attr_signal` (DirectConnection). Each run has 4 agents, `same_host=true`,
  and a 10 s steady-state window after discovery and graph sync.
- Profile: `perf record -a --call-graph dwarf` during the window only. Samples are attributed to the first owning
  library on the stack (Fast-DDS by subsystem, Fast-CDR, DSR, Qt). The headline CPU and latency come from runs without perf.

## 2. Results

### 2.1 Headline (4 agents, 360-float payload ≈ 1.4 KB)

| scenario | CPU per agent | p50 | p99 |
|---|---|---|---|
| 100 Hz each, SHM | 4.3 % core | 185 µs | 387 µs |
| 100 Hz each, SHM, synchronous publish | 3.9 % | 151 µs | 329 µs |
| 1 kHz each, SHM | 20.7 % | 140 µs | 541 µs |
| 1 kHz each, SHM, synchronous publish | 20.4 % | 128 µs | 320 µs |
| 1 kHz each, loopback UDP (`same_host=false`) | ~28 % | ~180 µs | ~480 µs |

No message loss in any run. Every agent that stayed up through a peer's whole send period received all of that peer's updates.

### 2.2 Where the agent CPU goes (% of agent samples)

| bucket | 100 Hz SHM | 1 kHz SHM | 1 kHz UDP |
|---|---:|---:|---:|
| Fast-DDS RTPS protocol (reliability, events, async flow controller) | 25.5 | 20.6 | 19.2 |
| Fast-DDS SHM transport (Boost.Interprocess semaphores, ports, copies) | 23.1 | 20.8 | 0 |
| Fast-DDS UDP transport | 3.0 | 2.4 | 32.6 |
| Fast-DDS DDS entities / history | 6.6 | 9.5 | 7.5 |
| Fast-DDS other (locks, condvars, statistics) | 7.6 | 7.8 | 6.5 |
| **Fast-DDS on stack (inclusive)** | **79** | **76** | **79** |
| Qt (cross-thread `postEvent`, event loop) | 14.8 | 17.2 | 14.3 |
| DSR graph / CRDT / API | 14.5 | 16.9 | 15.1 |
| Serialization (DSR↔CDR + Fast-CDR) | 4.0 | 4.4 | 4.3 |

Kernel time is 25–37 % of agent CPU (50 % with UDP), almost all thread wake-ups and futexes. The largest single
frames are `semaphore_post`/`semaphore_timed_wait` (~13 %), `QCoreApplication::postEvent` (7–8 %) and
`ResourceEvent::notify`/`event_service` (~7 %).

### 2.3 Large payload (64 KB: 16384 floats, 1 kHz each)

The SHM segment defaults to **512 KiB** per participant (`DSR_SHM_SEGMENT_SIZE` unset → Fast-DDS default). Every
update above **65,500 bytes is fragmented**, even over SHM. Fast-DDS fragments at the *smallest* `max_message_size`
of all registered transports (`NetworkFactory.cpp:161` in Fast-DDS), and CORTEX always registers a loopback-UDP
fallback capped at 65,500 (`core/rtps/dsrparticipant.cpp:206`). So a bigger segment alone changes nothing.

| variant | fragmentation samples | RTPS protocol share | Fast-DDS inclusive |
|---|---:|---:|---:|
| default (512 KiB segment) | ~6,300 | 21.1 % | 71.5 % |
| 8 MiB segment | ~6,100 | 21.4 % | 71.2 % |
| 8 MiB segment + 1 MiB SHM max message + no UDP fallback | **0** | **14.2 %** | **66.7 %** |

Repeat runs (4 per variant, no perf, median and range):

| variant | CPU per agent | p50 | p90 | p99 |
|---|---|---|---|---|
| default (512 KiB, fragmented) | 41 % [36–42] | 246 µs [220–276] | 394 µs [313–1253] | 1.3 ms [0.47–42] |
| 8 MiB segment (fragmented) | 41 % [25–42] | 261 µs [223–314] | 699 µs [308–12265] | 3.4 ms [0.56–25] |
| 8 MiB + 1 MiB SHM max message + SHM-only | **38 % [34–39]** | **226 µs [214–235]** | **315 µs [302–361]** | **0.72 ms [0.47–1.9]** |

Removing fragmentation saves a few points of CPU, but its main benefit is the **tail**: both fragmented variants
had runs with p99 of tens of ms, while the unfragmented one stayed under 2 ms in every run. One `8 MiB segment` run
is the hang in §4, so that row's statistics cover 3 agents in that run.

With 64 KB payloads CORTEX's own copies matter more than the transport: `std::variant` attribute copies are ~11 %
of samples, and `Attribute::deserialize_impl` is ~4 %.

## 3. Tuning to apply

1. **Synchronous publish mode** (`core/rtps/dsrpublisher.cpp:73`, `ASYNCHRONOUS_PUBLISH_MODE` →
   `SYNCHRONOUS_PUBLISH_MODE`). This removes the `dds.asyn` hop. **p99 −40 % at 1 kHz, −18 % at 100 Hz**, with no CPU change.
   Caveat: `write()` then runs the send on the caller's thread and can block for up to `max_blocking_time` when a
   reader's KEEP_LAST(64) history is full. Check this against the starvation reasoning in the comments in
   `dsrpublisher.cpp:106–113` before adopting it.
2. **No fragmentation for large attributes on one host.** Expose the SHM max message size and allow the UDP
   fallback to be dropped. This is a two-line patch in `dsrparticipant.cpp`, tested in this study:
   ```cpp
   apply_u32_env("DSR_SHM_MAX_MESSAGE_SIZE", 1, [&](uint32_t v) { shm_transport->max_message_size(v); });
   // and wrap the loopback-UDP descriptor in: if (env_u32_or("DSR_SHM_ONLY", 0) == 0) { ... }
   ```
   Then run with `DSR_SHM_SEGMENT_SIZE=8388608 DSR_SHM_MAX_MESSAGE_SIZE=1048576 DSR_SHM_ONLY=1`. The segment must be
   ≥ the max message size, sized for a few in-flight messages per writer. Dropping UDP means discovery is also SHM-only,
   so use it only when every agent is on one host.
3. Optional: `DSR_SHM_SEGMENT_SIZE` on its own does nothing useful for graph traffic of ≤64 KB messages. Raise it only
   together with item 2.
4. Larger wins are not in the transport. They are in the Qt queued hop (`api/dsr_api.cpp:405`, 15–17 %) and in attribute
   copies during the CRDT join (15–25 %, growing with payload size). They are worth doing whatever transport is used.

## 4. Open issue: reader live-lock (seen once)

In 1 of ~12 runs with 64 KB fragmented updates, agent 0 never exited after its peers shut down:

- Thread `dds.shm.7411` was at **100 % CPU** in `DSRParticipant::subscribe_impl`'s `while (true) take_next_sample(...)`
  loop (`core/include/dsr/core/rtps/dsrparticipant.h:128`). Every take failed in
  `CRDTPubSubType<MvregNodeAttrVec>::deserialize` → `Cdr::read_encapsulation` at the first byte (empty or truncated
  payload, `NotEnoughMemoryException`). The exception is caught and `deserialize` returns false (`CRDTPubSubTypes.h:81`).
- While spinning it holds the reader mutex. `dds.asyn` blocked in `StatefulWriter::intraprocess_delivery` →
  `StatefulReader::process_data_msg`. The agent's own writer thread blocked in `DataWriterImpl::write`, and the
  discovery thread blocked in `matched_reader_remove`. The result was a hard hang.
- Context: the peers had just left (`unmatched` lines in the log) mid-stream of fragmented samples.

This was not root-caused. Fast-DDS's `ReadTakeCommand` removes a sample whose deserialization fails, so something keeps
supplying undecodable samples. Suspects: incomplete fragmented changes from a writer that went away, or the intraprocess
path. To investigate, add a bounded iteration count or log to the take loop, and check whether `take_next_sample`
returns OK with `valid_data=false` for these. Real deployments with large attributes and agents joining and leaving
(the normal CORTEX case) are where this would bite.

## 5. Media plane (`robocomp/active_inference`, `common/media_transport/`)

- **Built for zero copy.** The IDL frames (`ImageFrame`, `Image360Frame`, `LidarFrame`, `ImuFrame`, `OdomFrame`) are
  fixed-capacity, plain structs. `SensorMediaPublisher` writes into `loan_sample()` slots.
  `zero_copy_possible()` (`media_transport.cpp:58`) warns loudly if a type stops being plain. Participants are
  SHM-only with a 32 MiB segment, so there is no fragmentation.
- **Data-sharing is OFF by default** (`PublisherConfig::data_sharing = false`, `Media.data_sharing` default false).
  With it off, each frame is serialised into the SHM segment and copied out, about 2.7 MB of extra memcpy per frame.
- **The comment justifying that default (`media_transport.h:51`) is deprecated.** It says data-sharing segments
  are remapped on participant discovery, so agents joining and leaving made consumers crash ("random SEGVs in
  cv::Mat/onnx/paint"). The history does not support it:
  - It was added on 2026-06-20 in `0e8dfd4f` ("fixed the EIgen Aligment problem and now it seems stable"). The same
    commit fixed Eigen alignment, which is a classic cause of exactly those random SEGVs.
  - Data-sharing was never actually active before 2026-10-10. Fast-DDS silently disables it for keyed types, and
    every media IDL was keyed on `stream_id` until `48543c5` removed the keys. The June crashes cannot have come
    from data-sharing.
  - Since `359eadb` (2026-10-09), readers copy only the newest valid frame out of the loan and drop torn copies
    (`is_sample_valid()`), so a consumer never holds a mapped frame across a callback.

  Action: re-measure with data-sharing ON under normal agent churn. If it stays stable, make it the default, keep
  `MEDIA_NO_DATASHARING` as the escape hatch, and replace the comment.
- Today it is enabled (`data_sharing = true`) in `config_shadow.toml`, `config_shadow_real.toml`, `config_p3bot.toml`.
  It is off in `config_kinova.toml` and in any config without the key.
- Even with data-sharing on, the reader makes one deliberate copy of the valid prefix (`drain_newest()`), so a slow
  callback cannot pin writer slots, and overwritten samples are dropped.
- **Implication:** the media plane may already get zero copy by default with Fast-DDS, once the churn concern is
  re-checked. That removes the main argument for moving it to another library. The graph plane's costs are mostly
  wake-ups, the Qt hop and the CRDT join, which a transport swap would not remove either.

## 6. Caveats

- Shared 4-vCPU VM: absolute latencies are noisier than on robot hardware, and p99 at 64 KB varies by up to 2 orders of magnitude between fragmented runs (§2.3).
- The 100 Hz profile has only ~800 agent samples, so read its buckets as ±3 points.
- The driver's callback calls `get_node` on every signal (~2–3 % of CPU, more at 64 KB).
- The bucket rules are regexes on symbol names. Libc and kernel time is charged to the first owning caller.
