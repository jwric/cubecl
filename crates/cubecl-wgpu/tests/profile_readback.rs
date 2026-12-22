//! Every profile window reads back its own timestamps, however many are left unread.
//!
//! Windows take turns with the buffers their timestamps come back in, and resolve them in the
//! submission of their last launch. A buffer handed on too early, or a resolve recorded ahead of
//! the pass it reads, gives a window the times of another.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::profile::{ProfileDuration, TimingMethod};
use cubecl_core::server::Handle;
use cubecl_environment::future::block_on;
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::WgpuRuntime;
use std::time::Duration;

/// Rounds of windows, so the later ones reuse the buffers of the earlier ones.
const ROUND_COUNT: usize = 4;
/// Windows a round leaves unread at once.
const WINDOW_COUNT: usize = 6;

const CELL_COUNT: usize = 1 << 16;
const CUBE_UNITS: u32 = 64;

/// Far enough apart that noise does not turn their windows' order around.
const SHORT_STEP_COUNT: u32 = 16;
const LONG_STEP_COUNT: u32 = 4096;

#[cube(launch)]
fn busy(cells: &mut [f32], steps: u32) {
    if ABSOLUTE_POS < cells.len() {
        let mut cell = cells[ABSOLUTE_POS];
        for _ in 0..steps {
            cell = cell * 0.999 + 1.0;
        }
        cells[ABSOLUTE_POS] = cell;
    }
}

fn launch(client: &Client, cells: &Handle, steps: u32) {
    busy::launch(
        client,
        CubeCount::Static((CELL_COUNT as u32).div_ceil(CUBE_UNITS), 1, 1),
        CubeDim::new_1d(CUBE_UNITS),
        // SAFETY: the buffer was created with `CELL_COUNT` floats.
        unsafe { BufferArg::from_raw_parts(cells.clone(), CELL_COUNT) },
        steps,
    );
}

fn duration(window: ProfileDuration) -> Duration {
    block_on(window.resolve())
        .expect("the window timed a launch")
        .duration()
}

#[test]
fn windows_left_unread_keep_their_own_times() {
    let client = <WgpuRuntime>::client(&Default::default());
    if client.properties().timing_method != TimingMethod::Device {
        eprintln!("skipped: the adapter has no timestamp queries");
        return;
    }
    let cells = client.create_from_slice(f32::as_bytes(&vec![1.0; CELL_COUNT]));
    // Compiled outside the windows.
    launch(&client, &cells, SHORT_STEP_COUNT);

    for _ in 0..ROUND_COUNT {
        let outer = client.profile_start().expect("the outer window opens");
        let windows = (0..WINDOW_COUNT).map(|index| {
            let steps = [SHORT_STEP_COUNT, LONG_STEP_COUNT][index % 2];
            let window = client.profile_start().expect("the window opens");
            launch(&client, &cells, steps);
            client.profile_end(window).expect("the window closes")
        });
        let mut windows: Vec<_> = windows.collect();
        let outer = client.profile_end(outer).expect("the outer window closes");

        // Two are dropped unread, a short one and a long one, and the others read newest first.
        windows.truncate(WINDOW_COUNT - 2);
        let mut times: Vec<_> = windows.into_iter().rev().map(duration).collect();
        times.reverse();
        let outer = duration(outer);

        let shortest_long = times.iter().skip(1).step_by(2).min().unwrap();
        let longest_short = times.iter().step_by(2).max().unwrap();
        assert!(shortest_long > longest_short, "{times:?}");
        assert!(outer >= times.iter().sum(), "{outer:?} around {times:?}");
    }
}
