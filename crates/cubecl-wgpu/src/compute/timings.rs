use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

use cubecl_common::profile::{Duration, Instant, ProfileDuration, ProfileTicks};
use cubecl_core::server::{ProfileError, ProfilingToken};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::collections::HashMap;
use cubecl_environment::sync::Mutex;
use wgpu::{QUERY_SIZE, QuerySet, QuerySetDescriptor, QueryType};

use crate::compute::device_poison::PoisonWatch;

type QuerySetId = u64;

/// Slot a profile's start timestamp is written to, once, by the pass that opens it.
const PROFILE_START_INDEX: u32 = 0;
/// Slot every pass of a live profile rewrites, so the last one to run marks the end.
const PROFILE_END_INDEX: u32 = 1;

/// Metal caps live `MTLCounterSampleBuffer`s at 32 per device; leave a little headroom.
const DEFAULT_MAX_METAL_TIMING_QUERY_SETS: u32 = 28;

/// Bounds the live timestamp [`QuerySet`]s on a single device.
///
/// Each timestamp query set is backed by a Metal `MTLCounterSampleBuffer`, capped at 32 live
/// per device; exceeding it fails the allocation, poisons profiling, and panics. Shared (via
/// [`Arc`]) by every [`QueryProfiler`] on the device so the total stays under the limit no
/// matter how many streams profile at once. Lock-free. Non-Metal backends use an
/// [unbounded](Self::unbounded) budget and are unaffected.
#[derive(Debug)]
pub struct TimestampQuerySetBudget {
    live: AtomicU32,
    max: u32,
}

impl TimestampQuerySetBudget {
    /// Metal budget, overridable via `CUBECL_MAX_METAL_TIMING_QUERY_SETS`.
    pub fn metal() -> Self {
        let max = std::env::var("CUBECL_MAX_METAL_TIMING_QUERY_SETS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MAX_METAL_TIMING_QUERY_SETS);
        Self {
            live: AtomicU32::new(0),
            max,
        }
    }

    /// Unbounded budget, for backends with no counter-sample-buffer limit.
    pub fn unbounded() -> Self {
        Self {
            live: AtomicU32::new(0),
            max: u32::MAX,
        }
    }

    /// Reserve one slot, lock-free. Returns `false` if already at `max`.
    pub(crate) fn try_acquire(&self) -> bool {
        let mut live = self.live.load(Ordering::Relaxed);
        loop {
            if live >= self.max {
                return false;
            }
            match self.live.compare_exchange_weak(
                live,
                live + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => live = actual,
            }
        }
    }

    /// Return `n` previously-acquired slots to the budget.
    fn release(&self, n: u32) {
        if n > 0 {
            self.live.fetch_sub(n, Ordering::Relaxed);
        }
    }
}

/// Where a backend samples a compute pass's timestamps, which decides both when they can be
/// resolved and what a window opened on the pass can hold besides its own work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestampSampling {
    /// As commands of the stream. Vulkan writes a pass's begin at the bottom of the pipe, once
    /// every command recorded before it has completed.
    InCommandStream,
    /// At the stage boundaries of the pass's encoder (Metal).
    AtStageBoundaries,
}

impl TimestampSampling {
    pub fn new(backend: wgpu::Backend) -> Self {
        match backend {
            wgpu::Backend::Metal => Self::AtStageBoundaries,
            _ => Self::InCommandStream,
        }
    }

    /// Whether a resolve has to wait for the command buffer holding the pass to complete, rather
    /// than only follow it in submission order.
    ///
    /// Metal writes the samples when the encoder retires: a resolve that runs earlier, even from
    /// a later command buffer, reads zeros.
    pub fn resolves_after_completion(self) -> bool {
        self == Self::AtStageBoundaries
    }

    /// Whether the queue has to be drained before a window opens, so the window times its own
    /// work and nothing submitted before it.
    ///
    /// Metal samples a pass's begin when its encoder starts, and orders an encoder after earlier
    /// work only through a buffer the two share. A pass that shares none starts beside whatever
    /// is still running, so the window holds that work's tail, and its contention for the
    /// device: a sample queued behind a read past the caches, which shares nothing with it by
    /// design, was timed at three times its own duration.
    pub fn drains_before_window(self) -> bool {
        self == Self::AtStageBoundaries
    }
}

/// Per-profiler allocation of timestamp query sets, backed by a shared device budget.
///
/// Allocates a fresh query set (one more live counter sample buffer) per profile while it can
/// reserve a slot from the device [`budget`](TimestampQuerySetBudget); once the budget is
/// exhausted it reuses its own sets round-robin instead of allocating past the hardware limit.
/// Reuse is safe because all of a device's streams submit to a single ordered queue, so a
/// set's timestamp-write and resolve always execute atomically and in submission order — the
/// only cost is that once the budget is exhausted a profile opens in a set an older one may
/// still have started in, rewriting that start, which autotune tolerates. Releases every slot
/// it holds on drop.
#[derive(Debug)]
struct QuerySetAllocator {
    /// Shared device budget of live timestamp query sets.
    budget: Arc<TimestampQuerySetBudget>,
    /// Budget slots currently held (released on drop). Starts at 1 — the caller reserves one
    /// slot before constructing the allocator.
    held: u32,
    /// Every distinct query set allocated so far; reused round-robin once the budget is
    /// exhausted.
    created: Vec<QuerySet>,
    /// Round-robin cursor into `created` for reuse.
    reuse_idx: usize,
}

impl QuerySetAllocator {
    /// Creates an allocator owning the one budget slot the caller reserved beforehand.
    fn new(budget: Arc<TimestampQuerySetBudget>) -> Self {
        Self {
            budget,
            held: 1,
            created: Vec::new(),
            reuse_idx: 0,
        }
    }

    /// Returns a query set for a new profile: a freshly allocated one while budget slots are
    /// available, otherwise an existing set reused round-robin.
    fn acquire(&mut self, device: &wgpu::Device) -> QuerySet {
        if (self.created.len() as u32) < self.held || self.budget.try_acquire() {
            // Hold a reserved slot we haven't materialised yet, or just acquired one.
            if self.created.len() as u32 >= self.held {
                self.held += 1;
            }
            let query_set = device.create_query_set(&QuerySetDescriptor {
                label: Some("CubeCL profile queries"),
                ty: QueryType::Timestamp,
                count: 2,
            });
            self.created.push(query_set.clone());
            query_set
        } else {
            let query_set = self.created[self.reuse_idx % self.created.len()].clone();
            self.reuse_idx = self.reuse_idx.wrapping_add(1);
            query_set
        }
    }
}

impl Drop for QuerySetAllocator {
    fn drop(&mut self) {
        // Return every reserved slot to the device budget.
        self.budget.release(self.held);
    }
}

#[derive(Debug)]
/// Struct encapsulating how timings are captured on wgpu.
pub struct QueryProfiler {
    timestamps: HashMap<ProfilingToken, Result<Timestamp, ProfileError>>,
    init_tokens: Vec<ProfilingToken>,
    query_set_pool: Vec<QuerySet>,
    query_sets: HashMap<QuerySetId, QuerySetItem>,
    /// Allocates this profiler's timestamp query sets within the shared device budget.
    allocator: QuerySetAllocator,
    readbacks: ReadbackPool,
    /// The window [`end_window`](Self::end_window) ended last, until it is taken.
    ended: Option<Result<TimestampReadback, ProfileError>>,
    current: Option<u64>,
    counter_token: u64,
    counter_query_set: u64,
    cleanups: Vec<QuerySetId>,
    sampling: TimestampSampling,
    queue_period: f64,
    epoch_tick: u64,
    epoch_instant: Instant,
}

/// The way of a window's timestamps back to the host.
#[derive(Debug)]
pub struct TimestampReadback {
    /// The commands that resolve the timestamps, where they
    /// [have to wait](TimestampSampling::resolves_after_completion) for the window's passes to
    /// complete. Elsewhere the encoder of those passes already holds them.
    pub deferred: Option<wgpu::CommandBuffer>,
    buffers: ReadbackBuffers,
}

/// Where a window's two timestamps are resolved, then copied to be mapped.
#[derive(Debug)]
struct ReadbackBuffers {
    resolve: wgpu::Buffer,
    map: wgpu::Buffer,
}

impl ReadbackBuffers {
    /// Offset of the end timestamp in `resolve`; the start one is at zero.
    const RESOLVED_END_OFFSET_BYTES: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
    const TIMESTAMP_BYTES: u64 = QUERY_SIZE as u64;

    fn new(device: &wgpu::Device) -> Self {
        Self {
            resolve: create_resolve_buffer(
                device,
                Self::RESOLVED_END_OFFSET_BYTES + Self::TIMESTAMP_BYTES,
            ),
            map: create_map_buffer(device, 2 * Self::TIMESTAMP_BYTES),
        }
    }

    /// Records the resolve of the start timestamp in `start` and the end one in `end`, and
    /// their copy side by side into the mappable buffer.
    fn record(&self, encoder: &mut wgpu::CommandEncoder, start: &QuerySet, end: &QuerySet) {
        let (end_offset, size) = (Self::RESOLVED_END_OFFSET_BYTES, Self::TIMESTAMP_BYTES);
        // Most windows end in the set they started in, which holds the two side by side.
        if start == end {
            let slots = PROFILE_START_INDEX..PROFILE_END_INDEX + 1;
            encoder.resolve_query_set(start, slots, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.map, 0, 2 * size);
            return;
        }

        let start_slot = PROFILE_START_INDEX..PROFILE_START_INDEX + 1;
        let end_slot = PROFILE_END_INDEX..PROFILE_END_INDEX + 1;
        encoder.resolve_query_set(start, start_slot, &self.resolve, 0);
        encoder.resolve_query_set(end, end_slot, &self.resolve, end_offset);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.map, 0, size);
        encoder.copy_buffer_to_buffer(&self.resolve, end_offset, &self.map, size, size);
    }

    /// The start and end timestamps, once the mappable buffer is mapped, which this ends.
    fn read(&self) -> (u64, u64) {
        let view = self
            .map
            .get_mapped_range(..)
            .expect("the buffer should be mapped");
        let ticks: [u64; 2] = bytemuck::pod_read_unaligned(&view);
        drop(view);
        self.map.unmap();
        (ticks[0], ticks[1])
    }
}

/// The readback buffers of windows already read, for the next windows to use again: a caller
/// that times every frame would otherwise create two buffers a frame.
///
/// Shared with the measurements, each of which gives its buffers back as it is read. One dropped
/// unread drops them instead, which ends their map if it is still pending.
#[derive(Clone, Debug, Default)]
struct ReadbackPool {
    idle: Arc<Mutex<Vec<ReadbackBuffers>>>,
}

impl ReadbackPool {
    /// How many buffer pairs are kept, so a caller that once left many windows unread does not
    /// hold their memory for good.
    const MAX_IDLE_COUNT: usize = 32;

    fn take(&self, device: &wgpu::Device) -> ReadbackBuffers {
        let idle = self.idle.lock().pop();
        idle.unwrap_or_else(|| ReadbackBuffers::new(device))
    }

    fn give_back(&self, buffers: ReadbackBuffers) {
        let mut idle = self.idle.lock();
        if idle.len() < Self::MAX_IDLE_COUNT {
            idle.push(buffers);
        }
    }
}

#[derive(Debug)]
pub struct Timestamp {
    start: Option<u64>,
    end: Option<u64>,
}

#[derive(Debug)]
struct QuerySetItem {
    query_set: QuerySet,
    // We only track references to the start query set
    num_ref: u32,
}

fn create_resolve_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CubeCL gpu -> cpu resolve buffer"),
        size,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn create_map_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CubeCL gpu -> cpu map buffer"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

// Measure a timestamp to align the CPU & GPU timelines.
#[cfg(feature = "profile-tracy")]
fn get_cur_timestamp(queue: &wgpu::Queue, device: &wgpu::Device, poison: &PoisonWatch) -> u64 {
    // Make sure no work is outstanding.

    use wgpu::BufferAddress;
    poison.wait_unless_lost(device, queue, None).unwrap();

    // Resolve a timestamp for the query set.
    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("CubeCL gpu -> cpu sync query_set"),
        ty: wgpu::QueryType::Timestamp,
        count: 1,
    });

    let resolve_buffer = create_resolve_buffer(device, QUERY_SIZE as u64);
    let map_buffer = create_map_buffer(device, QUERY_SIZE as u64);

    let mut timestamp_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgpu-profiler gpu -> cpu query timestamp"),
    });
    // This compute pass is purely to get a timestamp.
    timestamp_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("Write timestamp pass"),
        timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
            query_set: &query_set,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(0),
        }),
    });
    timestamp_encoder.write_timestamp(&query_set, 0);
    timestamp_encoder.resolve_query_set(&query_set, 0..1, &resolve_buffer, 0);
    // Workaround for https://github.com/gfx-rs/wgpu/issues/6406
    // TODO when that bug is fixed, merge these encoders together again
    let mut copy_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("wgpu-profiler gpu -> cpu copy timestamp"),
    });
    copy_encoder.copy_buffer_to_buffer(
        &resolve_buffer,
        0,
        &map_buffer,
        0,
        Some(QUERY_SIZE as BufferAddress),
    );

    let commands = [timestamp_encoder.finish(), copy_encoder.finish()];

    let submission = queue.submit(commands);
    map_buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());

    poison
        .wait_unless_lost(device, queue, Some(submission))
        .unwrap();

    let view = map_buffer.slice(..).get_mapped_range().unwrap();
    u64::from_le_bytes((*view).try_into().unwrap())
}

impl QueryProfiler {
    /// Creates a profiler drawing query sets from a shared device `budget`. The caller must
    /// have reserved one slot (via [`TimestampQuerySetBudget::try_acquire`]) beforehand; the
    /// profiler owns that slot and releases all it holds on drop.
    pub fn new(
        queue: &wgpu::Queue,
        #[allow(unused)] device: &wgpu::Device,
        #[allow(unused)] poison: &PoisonWatch,
        budget: Arc<TimestampQuerySetBudget>,
        sampling: TimestampSampling,
    ) -> Self {
        #[cfg(feature = "profile-tracy")]
        let sync_timestamps = get_cur_timestamp(queue, device, poison);

        #[cfg(not(feature = "profile-tracy"))]
        let sync_timestamps = 0;

        // Measure CPU timestamp to go along GPU timestamp.
        // This can't be 100% correct as this includes the time to rendezvous the GPU timestamp.
        // Guesstimate by saying the rendesvouz time is twice the submission time.
        let epoch_instant = Instant::now();

        Self {
            cleanups: Vec::new(),
            sampling,
            counter_query_set: 0,
            counter_token: 0,
            query_sets: HashMap::new(),
            query_set_pool: Vec::new(),
            allocator: QuerySetAllocator::new(budget),
            readbacks: ReadbackPool::default(),
            ended: None,
            current: None,
            timestamps: HashMap::new(),
            init_tokens: Vec::new(),
            queue_period: queue.get_timestamp_period() as f64,
            epoch_instant,
            epoch_tick: sync_timestamps,
        }
    }

    /// Start a new profiling using [device measurement](TimeMeasurement::Device).
    pub fn start_profile(&mut self) -> ProfilingToken {
        let token = ProfilingToken {
            id: self.counter_token,
        };
        self.counter_token += 1;
        self.init_tokens.push(token);
        self.timestamps.insert(
            token,
            Ok(Timestamp {
                start: None,
                end: None,
            }),
        );
        token
    }

    pub fn error(&mut self, error: ProfileError) {
        self.timestamps.iter_mut().for_each(|(_key, value)| {
            *value = Err(error.clone());
        });
    }

    /// Drop the window `token` opened without measuring it.
    ///
    /// Gives back the reference it holds on its start query set, which is what
    /// [`end_window`](Self::end_window) does, and stops there:
    /// no resolve, no copy, no map buffer, and no flush, because nothing is
    /// going to read this window. A token still waiting for a query set is
    /// simply gone when [`init_query_set`](Self::init_query_set) drains the
    /// queue, which skips what it cannot find.
    pub fn abandon_profile(&mut self, token: ProfilingToken) {
        let Some(Ok(Timestamp {
            start: Some(start), ..
        })) = self.timestamps.remove(&token)
        else {
            return;
        };

        self.release_start(start);
    }

    /// Where this profiler's timestamps are sampled, which says when the readback
    /// [`end_window`](Self::end_window) records may run, and what has to be drained before a
    /// window opens.
    pub fn sampling(&self) -> TimestampSampling {
        self.sampling
    }

    /// End `token`'s window after the passes `encoder` holds, for
    /// [`take_ended`](Self::take_ended) to hand over once those are submitted.
    pub fn end_window(
        &mut self,
        token: ProfilingToken,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        self.ended = Some(self.record_readback(token, device, encoder));
    }

    /// The readback of the window ended last, which the caller has submitted.
    ///
    /// # Errors
    ///
    /// When the window was unknown, timed nothing or failed.
    pub fn take_ended(&mut self) -> Result<TimestampReadback, ProfileError> {
        self.ended.take().unwrap_or_else(|| {
            Err(ProfileError::NotRegistered {
                backtrace: BackTrace::capture(),
            })
        })
    }

    /// Records the resolve of the timestamps of `token`'s window in `encoder`, or, where
    /// [`sampling`](Self::sampling) has it wait for the window's passes to complete, in commands
    /// the readback holds.
    fn record_readback(
        &mut self,
        token: ProfilingToken,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<TimestampReadback, ProfileError> {
        let timestamps =
            self.timestamps
                .remove(&token)
                .ok_or_else(|| ProfileError::NotRegistered {
                    backtrace: BackTrace::capture(),
                })?;
        let mut timestamps = timestamps?;
        let Timestamp { start, end } = &mut timestamps;

        *end = self.current;

        let (Some(start), Some(end)) = (*start, *end) else {
            // Nothing the window enqueued was timestamped, so there is no timing to resolve.
            //
            // This used to answer with `from_start_end(now, now)` — a duration of exactly zero —
            // on the reading that an empty window logically took no time. But the two cases are
            // indistinguishable here: a window that dispatched nothing and a window whose work
            // never reached a timestamped pass both arrive with no query set, and the second is
            // a kernel that ran. Answering either with zero hands the caller a measurement that
            // was never taken, and zero is the fastest result there is, so it wins every
            // comparison it enters. An autotune round short-circuited on one of these and
            // persisted the slowest candidate it had.
            //
            // So the absence stays an absence. A caller that wants a number for an empty window
            // can map this to zero itself, having decided that is what it means.
            return Err(ProfileError::NotMeasured {
                backtrace: BackTrace::capture(),
            });
        };

        self.release_start(start);
        let (Some(start_set), Some(end_set)) =
            (self.query_sets.get(&start), self.query_sets.get(&end))
        else {
            return Err(ProfileError::Unknown {
                reason: format!(
                    "Can't resolve the query sets: start={start} end={end}, live sets (id, refs): \
                     {:?}",
                    self.query_sets
                        .iter()
                        .map(|(id, item)| (*id, item.num_ref))
                        .collect::<Vec<_>>(),
                ),
                backtrace: BackTrace::capture(),
            });
        };

        let buffers = self.readbacks.take(device);
        let deferred = match self.sampling.resolves_after_completion() {
            true => {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CubeCL profile readback"),
                });
                buffers.record(&mut encoder, &start_set.query_set, &end_set.query_set);
                Some(encoder.finish())
            }
            false => {
                buffers.record(encoder, &start_set.query_set, &end_set.query_set);
                None
            }
        };

        Ok(TimestampReadback { deferred, buffers })
    }

    /// Gives back the reference a window holds on the query set it started in.
    fn release_start(&mut self, start: QuerySetId) {
        if let Some(query_set) = self.query_sets.get_mut(&start) {
            query_set.num_ref -= 1;
            if query_set.num_ref == 0 {
                self.cleanups.push(start);
            }
        }
    }

    /// Starts reading `readback`, whose commands are submitted, and holds `poll_signal` until it
    /// has arrived.
    pub fn stop_profile(
        &self,
        readback: TimestampReadback,
        poll_signal: Arc<()>,
        poison: &PoisonWatch,
    ) -> ProfileDuration {
        let buffers = readback.buffers;
        let readbacks = self.readbacks.clone();
        let period = self.queue_period;
        let epoch_tick = self.epoch_tick;
        let epoch_instant = self.epoch_instant;

        // The map starts now, not when the measurement is first read, and the
        // poll handle lives only until it completes. A caller may keep the
        // measurement unread for a whole pass, and a handle held that long
        // keeps the poll thread spinning on an idle queue with no map to
        // drive. A map that never completes still releases it: dropping the
        // buffers aborts the map and calls this back.
        let (sender, rec) = cubecl_environment::future::channel::bounded(1);
        poison.wake_on_loss(&sender);
        buffers
            .map
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |v| {
                core::mem::drop(poll_signal);
                // This might fail if the channel is closed (eg. the future is dropped).
                // This is fine, just means results aren't needed anymore.
                let _ = sender.try_send(v);
            });

        ProfileDuration::new_device_time_maybe(async move {
            match rec.recv().await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    log::warn!("wgpu: a profile's timestamps could not be mapped ({err})");
                    return None;
                }
                // Closed by a device loss, which the device-lost callback has logged.
                Err(_) => return None,
            }

            let (raw_start, raw_end) = buffers.read();
            readbacks.give_back(buffers);

            // The window's two ends have to have been written, and in order.
            //
            // A slot the GPU never wrote back reads as zero, and an end that
            // precedes its start is a pair that does not describe one span --
            // observed on Metal, where the two ends resolved from passes the
            // device had not ordered that way, some microseconds apart.
            //
            // Both used to reach `duration()`, which subtracts saturating and
            // so answered zero. Zero is the fastest duration there is, so an
            // autotune candidate carrying one wins every comparison it enters:
            // that is how an unmeasured row came to be cached as the best.
            // Neither is a measurement, so neither gets a number.
            if raw_start == 0 || raw_end == 0 || raw_end <= raw_start {
                return None;
            }

            // Get nr. of ticks since epoch.
            let data_start = raw_start.saturating_sub(epoch_tick);
            let data_end = raw_end.saturating_sub(epoch_tick);

            // Convert to a duration.
            let start_duration = Duration::from_nanos((data_start as f64 * period) as u64);
            let end_duration = Duration::from_nanos((data_end as f64 * period) as u64);

            // Convert to an `Instant`.
            let instant_start = epoch_instant + start_duration;
            let instant_end = epoch_instant + end_duration;

            Some(ProfileTicks::from_start_end(instant_start, instant_end))
        })
    }

    /// Returns the timestamp writes a [`wgpu::ComputePass`] about to be opened should carry.
    ///
    /// A pass that opens one or more profiles writes both ends of a fresh query set. Every
    /// later pass of a live profile rewrites only the end slot of that same set, so the window
    /// closes on the last pass of the region instead of the first; a pass outside any profile
    /// writes nothing.
    ///
    /// Also performs cleanup of old [query set](QuerySet).
    pub fn register_profile_device(
        &mut self,
        device: &wgpu::Device,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (query_set_id, beginning_of_pass_write_index) = match self.init_query_set() {
            Some(info) => {
                self.new_query_set(info, device);
                (info.0, Some(PROFILE_START_INDEX))
            }
            None if self.timestamps.is_empty() => return None,
            None => (self.current?, None),
        };

        let item = self.query_sets.get(&query_set_id)?;

        Some(wgpu::ComputePassTimestampWrites {
            query_set: &item.query_set,
            beginning_of_pass_write_index,
            end_of_pass_write_index: Some(PROFILE_END_INDEX),
        })
    }

    fn new_query_set(&mut self, query_set_info: (u64, u32), device: &wgpu::Device) {
        let (query_set_id, num_ref) = query_set_info;
        let query_set = match self.query_set_pool.pop() {
            // Recycle a set we already own and are done with.
            Some(pool) => pool,
            // Otherwise allocate a new set or reuse one within the device budget.
            None => self.allocator.acquire(device),
        };

        let slot = QuerySetItem { query_set, num_ref };
        self.query_sets.insert(query_set_id, slot);
    }

    fn init_query_set(&mut self) -> Option<(QuerySetId, u32)> {
        let mut query_set_id = None;
        let mut count = 0;

        for token in self.init_tokens.drain(..) {
            if let Some(Ok(Timestamp { start, .. })) = &mut self.timestamps.get_mut(&token) {
                count += 1;
                let id = match query_set_id {
                    Some(id) => id,
                    None => {
                        let id = self.counter_query_set;
                        self.counter_query_set += 1;
                        self.current = Some(id);
                        query_set_id = Some(id);
                        id
                    }
                };

                *start = Some(id);
            }
        }

        // We only cleanup old query sets when creating a new one, since we don't know if we need
        // the end timing of the last query set.
        self.cleanup_query_sets();

        query_set_id.map(|v| (v, count))
    }

    /// Recycle the query sets nothing starts in any more.
    ///
    /// The set [`current`](Self::current) names is held back even when its start references are
    /// all gone, because it is still the *end* marker:
    /// [`end_window`](Self::end_window) writes `end = self.current` and then
    /// resolves it, so recycling it here leaves a profile that started earlier unable to read its
    /// own end timestamp.
    fn cleanup_query_sets(&mut self) {
        let mut cleanups = core::mem::take(&mut self.cleanups);

        cleanups.retain(|key| {
            if Some(*key) == self.current {
                return true;
            }

            let removed = self
                .query_sets
                .remove(key)
                .expect("Unknown query set cleaned up");
            self.query_set_pool.push(removed.query_set);

            false
        });

        self.cleanups = cleanups;
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use cubecl_environment::future;

    fn noop_device() -> wgpu::Device {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::NOOP;
        descriptor.backend_options.noop.enable = true;
        let adapter = wgpu::Instance::new(descriptor).request_adapter(&Default::default());
        let adapter = future::block_on(adapter).expect("the noop adapter exists");
        let device = adapter.request_device(&Default::default());
        future::block_on(device).expect("the noop device opens").0
    }

    #[test]
    fn a_window_takes_the_buffers_of_one_already_read() {
        let device = noop_device();
        let pool = ReadbackPool::default();
        let first = pool.take(&device);
        let map = first.map.clone();

        let second = pool.take(&device);
        assert_ne!(second.map, map, "the first window is still unread");

        pool.give_back(first);
        assert_eq!(pool.take(&device).map, map);
    }

    #[test]
    fn a_pool_keeps_no_more_than_its_limit() {
        let device = noop_device();
        let pool = ReadbackPool::default();
        for _ in 0..=ReadbackPool::MAX_IDLE_COUNT {
            pool.give_back(ReadbackBuffers::new(&device));
        }
        assert_eq!(pool.idle.lock().len(), ReadbackPool::MAX_IDLE_COUNT);
    }
}
