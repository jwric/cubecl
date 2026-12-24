use std::{
    cell::UnsafeCell,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
};

use crossbeam_utils::CachePadded;
use cubecl_llvm::{PlironData, PlironEngine};

use crate::compute::threadpool::{
    ThreadTask, completion_counter::CompletionCounter, part_dealer::PartDealer,
};

/// A launch in the pool, which ends with its last part.
///
/// It waits for no worker that comes once the parts are all dealt: another thread may hold the core
/// of one for milliseconds.
pub struct Launch {
    engine: PlironEngine,
    parts: PartDealer,
    data: LaunchData,
    /// The parts that no task has counted off yet, which it does once they have run.
    unfinished: CachePadded<AtomicU32>,
    /// How many launches of the stream complete before this one starts.
    after: u64,
    completion: Arc<CompletionCounter>,
}

impl Launch {
    pub fn new(
        engine: PlironEngine,
        data: PlironData,
        parts: PartDealer,
        after: u64,
        completion: Arc<CompletionCounter>,
    ) -> Self {
        Self {
            engine,
            data: LaunchData::new(data),
            unfinished: CachePadded::new(AtomicU32::new(parts.part_count())),
            parts,
            after,
            completion,
        }
    }

    pub fn needs_parallelism(&self) -> bool {
        self.engine.requirements().needs_parallelism
    }

    /// Runs parts until none is left to deal, and completes the launch if they were its last.
    fn run(&self) {
        let mut ran = 0;
        while let Some(part) = self.parts.deal() {
            // SAFETY: This task holds `part`, which it has not counted off.
            let data = unsafe { self.data.get() };
            self.engine.run_kernel(data, part);
            ran += 1;
        }
        // AcqRel: whoever counts the last part off has seen what every other one wrote.
        if ran > 0 && self.unfinished.fetch_sub(ran, Ordering::AcqRel) == ran {
            // Release `SharedData::keepalive` bindings before signaling completion so
            // `LaunchProgress::wait` observes every keepalive binding already dropped.
            // SAFETY: This task counted the last part off.
            unsafe { self.data.release() };
            self.completion.complete_launch();
        }
    }
}

/// The arguments of a launch, until its last part has run.
///
/// A task reads them only while it holds a part it has not counted off, and the one that counts the
/// last part off releases them. So no task reads them once they are released, or while they are.
struct LaunchData(UnsafeCell<Option<PlironData>>);

/// SAFETY: `PlironData` is `Sync`, for the tasks that read it at once, and `Send`, for the one that
/// drops it. That one is alone with it, as `LaunchData::get` and `LaunchData::release` demand.
unsafe impl Sync for LaunchData {}

impl LaunchData {
    fn new(data: PlironData) -> Self {
        Self(UnsafeCell::new(Some(data)))
    }

    /// # Safety
    ///
    /// The calling task holds a part of the launch that it has not counted off, and counts it off
    /// only once it is done with the arguments.
    unsafe fn get(&self) -> &PlironData {
        // SAFETY: The caller's part is not counted off, so the last one is not either, and no task
        // may release the arguments yet.
        unsafe { &*self.0.get() }
            .as_ref()
            .expect("a launch should hold its arguments until its last part has run")
    }

    /// Drops the arguments.
    ///
    /// # Safety
    ///
    /// The calling task counted the last part of the launch off, and saw every other task's count.
    unsafe fn release(&self) {
        // SAFETY: Every part is counted off, so no task holds one to read the arguments by.
        drop(unsafe { &mut *self.0.get() }.take());
    }
}

/// One worker's share of a launch: the parts it is dealt until none is left.
#[derive(Clone)]
pub struct ComputeTask(pub Arc<Launch>);

impl ThreadTask for ComputeTask {
    fn is_ready(&self) -> bool {
        self.0.completion.completed() >= self.0.after
    }
}

impl ComputeTask {
    pub fn compute(&mut self) {
        self.0.run();
    }
}
