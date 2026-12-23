//! A process exits cleanly while the driver still works on the device's kernels.
//!
//! NVIDIA's Vulkan driver recompiles hot shaders on a thread of its own, some seconds and some
//! hundred dispatches into a run. Its exit handlers free the compiler under that thread, which
//! crashes a process that exits with its device open, now and then. A plain build can pass this
//! test by luck; `AddressSanitizer` reports the use after free in a good part of the exits:
//!
//! ```sh
//! RUSTFLAGS=-Zsanitizer=address ASAN_OPTIONS=detect_leaks=0 cargo +nightly test --release \
//!     --target x86_64-unknown-linux-gnu -p cubecl-wgpu --test exit_teardown -- --ignored
//! ```
//!
//! The process has to exit for the race to exist, so the test runs itself again as a child that
//! keeps a few branchy kernels hot and returns, and checks how each child ended.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_environment::future::block_on;
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::WgpuRuntime;
use std::process::Command;

/// Set in the child's environment only.
const CHILD: &str = "CUBECL_WGPU_EXIT_TEARDOWN_CHILD";

const TEST: &str = "a_process_exits_cleanly_while_the_driver_recompiles_its_kernels";

/// Exits to check, enough for one to fail under `AddressSanitizer` if any would.
const EXIT_COUNT: usize = 20;

const VARIANT_COUNT: u32 = 4;
const DISPATCHES_PER_VARIANT: usize = 150;

/// The branches of [`branchy`], which make its compilation long.
const CASE_COUNT: u32 = 48;
const STEP_COUNT: u32 = 64;

const WIDTH: u32 = 256;
const CELL_COUNT: usize = (WIDTH * WIDTH) as usize;

/// Folds [`STEP_COUNT`] steps into each cell, each through the one branch of [`CASE_COUNT`] its
/// position picks.
#[cube(launch)]
fn branchy(cells: &mut [f32], #[comptime] variant: u32, #[comptime] cases: u32) {
    let index = (ABSOLUTE_POS_Y * WIDTH + ABSOLUTE_POS_X) as usize;
    if index < cells.len() {
        let x = f32::cast_from(ABSOLUTE_POS_X) * 0.01;
        let y = f32::cast_from(ABSOLUTE_POS_Y) * 0.01;
        let mut cell = cells[index];
        for step in 0..STEP_COUNT {
            let kind = (step + index as u32) % cases;
            #[unroll]
            for case in 0..cases {
                if kind == case {
                    let a = f32::cast_from((variant * 37 + case * 13 + 1) % 997) * 0.0013;
                    let b = f32::cast_from((variant * 19 + case * 29 + 7) % 991) * 0.0007;
                    let distance = ((x - a) * (x - a) + (y - b) * (y - b)).sqrt();
                    let weight = (0.5 - distance * 2.0).clamp(0.0, 1.0);
                    cell = cell * (1.0 - weight * 0.5)
                        + ((x * a + cell).sin() + (y * b + cell).cos()) * weight * 0.25;
                }
            }
        }
        cells[index] = cell;
    }
}

#[test]
#[ignore = "runs for a minute, and only NVIDIA's Vulkan driver can fail it"]
fn a_process_exits_cleanly_while_the_driver_recompiles_its_kernels() {
    if std::env::var_os(CHILD).is_some() {
        return keep_kernels_hot();
    }
    for exit in 0..EXIT_COUNT {
        let output = Command::new(std::env::current_exe().expect("the test binary has a path"))
            .args(["--exact", TEST, "--ignored", "--test-threads=1"])
            .env(CHILD, "1")
            // A kernel the driver finds in its cache is compiled no more.
            .env("__GL_SHADER_DISK_CACHE", "0")
            .output()
            .expect("the child runs");
        assert!(
            output.status.success(),
            "exit {exit} ended with {}:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn keep_kernels_hot() {
    let client = <WgpuRuntime>::client(&Default::default());
    let cells = client.create_from_slice(f32::as_bytes(&vec![1.0; CELL_COUNT]));
    for variant in 0..VARIANT_COUNT {
        for _ in 0..DISPATCHES_PER_VARIANT {
            branchy::launch(
                &client,
                CubeCount::Static(120, 68, 1),
                CubeDim::new_2d(16, 16),
                // SAFETY: the buffer was created with `CELL_COUNT` floats.
                unsafe { BufferArg::from_raw_parts(cells.clone(), CELL_COUNT) },
                variant,
                CASE_COUNT,
            );
            block_on(client.sync()).expect("the device runs the kernel");
        }
    }
}
