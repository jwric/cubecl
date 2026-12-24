use cubecl_core::CubeDim;
use cubecl_server::memory_management::PageUpdate;
use cubecl_server::{
    memory_management::{ErrorGraph, MemoryManagement},
    storage::BytesStorage,
};
use std::sync::{Arc, OnceLock};

use cubecl_llvm::{KernelRequirements, PlironData, PlironEngine, SharedMemories};

use crate::compute::{
    schedule::BindingsResource,
    threadpool::{
        completion_counter::LaunchProgress,
        compute_task::{ComputeTask, Launch},
        part_dealer::PartDealer,
        scheduler::{Scheduler, SchedulerVariant},
    },
};

pub mod completion_counter;
pub mod compute_task;
pub mod part_dealer;
pub mod scheduler;

trait ThreadTask {
    fn is_ready(&self) -> bool;
}

static INSTANCE: OnceLock<spin::Mutex<Threadpool>> = OnceLock::new();

/// The kernel runner is responsible to manage shared memory as well as threads to execute kernels.
///
/// A single kernel runner is currently used for all kernels.
/// To register work, you have to use the execution queue.
pub struct Threadpool {
    scheduler: Scheduler,
}

impl Threadpool {
    /// Resolves the global execution queue instance.
    pub fn get() -> &'static spin::Mutex<Self> {
        INSTANCE.get_or_init(|| spin::Mutex::new(Self::init()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_data(
        &mut self,
        pliron_engine: PlironEngine,
        bindings: BindingsResource,
        cube_dim: CubeDim,
        cube_count: [u32; 3],
        memory: &mut MemoryManagement<BytesStorage>,
        failures: &mut ErrorGraph,
        progress: &mut LaunchProgress,
    ) {
        let requirements = pliron_engine.requirements().clone();

        let BindingsResource { resources, info } = bindings;
        let mut buffer_ptrs: Vec<*mut std::ffi::c_void> = resources
            .iter()
            .map(|resource| {
                resource.resource().get_write_ptr_and_length().0 as *mut std::ffi::c_void
            })
            .collect();
        reserve_shared_memories(
            memory,
            failures,
            &requirements.shared_memories,
            &mut buffer_ptrs,
        );
        // Pin the resources for the launch's lifetime (see
        // `SharedData::keepalive`).
        let keepalive: Vec<Box<dyn std::any::Any + Send>> = resources
            .into_iter()
            .map(|resource| Box::new(resource) as Box<dyn std::any::Any + Send>)
            .collect();
        let base_data = PlironData::new(buffer_ptrs, info.data, cube_count, keepalive);

        // SAFETY: `keepalive` owns every `ManagedResource` referenced by `buffer_ptrs`, and
        // shared-memory launches drained the stream before reserving from `memory`.
        unsafe { self.dispatch(&pliron_engine, base_data, cube_dim, progress) };
    }
}

impl Threadpool {
    fn init() -> Self {
        let scheduler = Scheduler::new(SchedulerVariant::Dispatcher);

        Self { scheduler }
    }

    /// Dispatches a pre-built launch ordered on `progress`, cut into the parts its tasks run.
    ///
    /// # Guarantees
    ///
    /// Orders the launch after prior work on `progress`. When `pliron_engine` requires cube-wide
    /// parallelism, it has a task for every unit of a cube, and every task a worker of its own.
    ///
    /// # Safety
    ///
    /// Every pointer in `base_data.shared.buffer_ptrs` must remain valid and free of unsynchronized
    /// aliasing until `progress` completes the launch.
    pub(crate) unsafe fn dispatch(
        &mut self,
        pliron_engine: &PlironEngine,
        base_data: PlironData,
        cube_dim: CubeDim,
        progress: &mut LaunchProgress,
    ) {
        let cubes = base_data.cube_count.into_iter().map(u64::from).product();
        if cubes == 0 {
            return;
        }

        let parts = match runs_units_apart(pliron_engine.requirements()) {
            true => PartDealer::per_unit(cubes, cube_dim),
            false => PartDealer::even(cubes, cube_dim, self.scheduler.core_count() as u32),
        };
        // A cube barrier only completes if every unit of the cube is running, so such a kernel
        // needs as many workers as the cube has units.
        let tasks = parts.task_count() as usize;
        self.scheduler.ensure_workers(tasks);

        let launch = Arc::new(Launch::new(
            pliron_engine.clone(),
            base_data,
            parts,
            progress.issue(),
            Arc::clone(progress.counter()),
        ));
        self.scheduler.send(vec![ComputeTask(launch); tasks]);
    }
}

/// Whether each unit goes through the cubes on its own: the units of a cube wait for each other,
/// or the cubes use the same shared memory one after the other.
fn runs_units_apart(requirements: &KernelRequirements) -> bool {
    requirements.needs_parallelism || !requirements.shared_memories.blocks.is_empty()
}

/// Reserves the shared memory of a launch out of the stream's dedicated pool, and writes each
/// block into the slot of `table` the kernel reads it from. Those slots follow the buffers, so
/// the table is padded first when the kernel takes fewer buffers than the launch provides.
///
/// Blocks requiring more than the pool's SIMD alignment are over-reserved and their bases
/// rounded up.
///
/// The reservations are released right away: shared-memory launches never overlap — the stream
/// drains before enqueuing one (see `CpuStream::enqueue_task`).
fn reserve_shared_memories(
    memory: &mut MemoryManagement<BytesStorage>,
    failures: &mut ErrorGraph,
    shared_memories: &SharedMemories,
    table: &mut Vec<*mut std::ffi::c_void>,
) {
    let end = shared_memories.base + shared_memories.blocks.len();
    if table.len() < end {
        table.resize(end, core::ptr::null_mut());
    }

    // The handles are held until every block is reserved: releasing one right away would let
    // the pool hand the same memory out to the next shared memory of the same launch.
    let mut handles = Vec::with_capacity(shared_memories.blocks.len());

    for (slot, block) in shared_memories.blocks.iter().enumerate() {
        let padding = if block.align > BytesStorage::ALIGNMENT {
            block.align - 1
        } else {
            0
        };
        let handle = memory
            .reserve((block.size + padding) as u64, PageUpdate::Allow, failures)
            .expect("Failed to reserve the shared memory of the launch");
        let reserved = memory
            .get_resource(handle.to_binding(), None, None)
            .expect("Failed to resolve the shared memory of the launch");
        handles.push(handle);

        let (ptr, _) = reserved.get_write_ptr_and_length();
        let ptr = ptr.wrapping_add(ptr.align_offset(block.align));
        table[shared_memories.base + slot] = ptr as *mut std::ffi::c_void;
    }
}
