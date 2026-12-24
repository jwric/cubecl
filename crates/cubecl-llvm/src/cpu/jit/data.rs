use crate::cpu::synchronization::SYNC_CUBE_STATE_LEN;
use cubecl_core::ir::settings::Dim3;
use std::{
    ffi::c_void,
    ops::Range,
    sync::{Arc, atomic::AtomicU32},
};

/// Resources shared by all units of a launch.
#[derive(Default)]
pub struct SharedData {
    pub buffer_ptrs: Vec<*mut c_void>,
    pub metadata: Vec<u64>,
    /// Shared barrier counters, initialized to zero.
    pub sync_cube_state: [AtomicU32; SYNC_CUBE_STATE_LEN],
    /// Keeps buffer storage alive until the launch completes.
    pub keepalive: Vec<Box<dyn std::any::Any + Send>>,
}

/// SAFETY: Buffer and shared memory storage outlive the launch. Barrier counters are
/// atomic, and `keepalive` contents are only dropped, never accessed concurrently.
unsafe impl Send for SharedData {}
unsafe impl Sync for SharedData {}

/// The arguments every call of a launch hands its kernel.
#[derive(Clone, Default)]
pub struct PlironData {
    pub shared: Arc<SharedData>,
    /// The cubes of the grid along x, y and z.
    pub cube_count: [u32; 3],
}

impl PlironData {
    pub fn new(
        buffer_ptrs: Vec<*mut c_void>,
        metadata: Vec<u64>,
        cube_count: [u32; 3],
        keepalive: Vec<Box<dyn std::any::Any + Send>>,
    ) -> Self {
        Self {
            shared: Arc::new(SharedData {
                buffer_ptrs,
                metadata,
                sync_cube_state: Default::default(),
                keepalive,
            }),
            cube_count,
        }
    }
}

/// The part of a launch that one call of its kernel runs: `units` in each of `cubes`.
///
/// # Assumptions
///
/// A kernel that needs parallelism runs one unit a call. Any other runs whole layers of
/// [`units_per_layer`](Self::units_per_layer), so the loops over the axes inside a layer keep the
/// constant extents that LLVM unrolls and vectorizes them by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelPart {
    /// Positions in the grid, x first, then y.
    pub cubes: Range<u64>,
    /// Positions in a cube, x first, then y.
    pub units: Range<u32>,
}

impl KernelPart {
    /// The units one step along the outermost axis of a cube holds.
    pub fn units_per_layer(cube_dim: Dim3) -> u32 {
        [1, cube_dim.x, cube_dim.x * cube_dim.y][Self::layer_axis(cube_dim)]
    }

    /// The outermost axis along which a cube has more than one unit, and x for a cube of one.
    pub(crate) fn layer_axis(cube_dim: Dim3) -> usize {
        match cube_dim {
            Dim3 { z: 2.., .. } => 2,
            Dim3 { y: 2.., .. } => 1,
            _ => 0,
        }
    }
}
