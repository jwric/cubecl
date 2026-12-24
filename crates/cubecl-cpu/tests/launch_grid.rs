//! Which units of a launch grid run, however the launch is spread over the cores.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::server::Handle;
use cubecl_cpu::CpuRuntime;
use cubecl_server::runtime::Runtime;

/// Grids around the edges of how a launch is cut: a lone cube, fewer cubes than cores, one more
/// than a power of two, rows and layers that a cut falls inside of, and many small cubes.
const GRIDS: [[u32; 3]; 7] = [
    [1, 1, 1],
    [2, 1, 1],
    [1, 3, 1],
    [33, 1, 1],
    [5, 7, 3],
    [1, 1, 65],
    [257, 19, 1],
];

const CUBE_DIMS: [CubeDim; 7] = [
    CubeDim::new_single(),
    CubeDim::new_1d(7),
    CubeDim::new_1d(256),
    CubeDim::new_2d(1, 32),
    CubeDim::new_2d(8, 8),
    CubeDim::new_3d(4, 3, 5),
    CubeDim::new_3d(1, 1, 3),
];

/// Counts the runs of each unit, and folds its position along every axis into one number.
#[cube(launch)]
fn record_unit(runs: &[Atomic<u32>], positions: &mut [u32]) {
    let x = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
    let y = CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y;
    let z = CUBE_POS_Z * CUBE_DIM_Z + UNIT_POS_Z;
    let width = CUBE_COUNT_X * CUBE_DIM_X;
    let height = CUBE_COUNT_Y * CUBE_DIM_Y;
    runs[ABSOLUTE_POS].fetch_add(1);
    positions[ABSOLUTE_POS] = x + width * (y + height * z);
}

/// Counts the runs of each unit past a cube barrier, and records how many units of its cube the
/// barrier had let in by then.
#[cube(launch)]
fn record_unit_past_barrier(runs: &[Atomic<u32>], arrived: &[Atomic<u32>], seen: &mut [u32]) {
    arrived[CUBE_POS].fetch_add(1);
    sync_cube();
    runs[ABSOLUTE_POS].fetch_add(1);
    seen[ABSOLUTE_POS] = arrived[CUBE_POS].load();
}

/// Each cube adds up its own terms in shared memory, which the next cube finds as this one left it.
#[cube(launch)]
fn sum_in_shared_memory(sums: &mut [u32], #[comptime] terms: usize) {
    let mut scratch = Shared::<[u32]>::new_slice(terms);
    for i in 0..terms {
        scratch[i] = CUBE_POS as u32 + i as u32;
    }
    let mut sum = 0u32;
    for i in 0..terms {
        sum += scratch[i];
    }
    sums[CUBE_POS] = sum;
}

#[cube(launch)]
fn double_plus_one(values: &mut [u32]) {
    values[ABSOLUTE_POS] = values[ABSOLUTE_POS] * 2 + 1;
}

fn client() -> Client {
    CpuRuntime::client(&Default::default())
}

fn zeros(client: &Client, len: usize) -> Handle {
    client.create_from_slice(u32::as_bytes(&vec![0; len]))
}

fn read(client: &Client, handle: Handle) -> Vec<u32> {
    u32::from_bytes(&client.read_one(handle).unwrap()).to_vec()
}

fn arg(handle: &Handle, len: usize) -> BufferArg {
    // SAFETY: every caller passes the length `handle` was created with.
    unsafe { BufferArg::from_raw_parts(handle.clone(), len) }
}

/// Every pair of a grid and a cube dimension, with the units they hold.
fn launches() -> impl Iterator<Item = ([u32; 3], CubeDim, usize)> {
    GRIDS.into_iter().flat_map(|grid| {
        CUBE_DIMS.into_iter().map(move |cube_dim| {
            let cubes: u32 = grid.iter().product();
            (grid, cube_dim, (cubes * cube_dim.num_elems()) as usize)
        })
    })
}

/// The [`launches`] that take a few threads through a few barriers. Each unit of a cube is a thread
/// that spins at the barrier, so past the cores of the machine a barrier takes a turn of each.
fn barrier_launches() -> impl Iterator<Item = ([u32; 3], CubeDim, usize)> {
    launches().filter(|([x, y, z], cube_dim, _)| x * y * z <= 33 && cube_dim.num_elems() <= 7)
}

fn count([x, y, z]: [u32; 3]) -> CubeCount {
    CubeCount::Static(x, y, z)
}

/// The position [`record_unit`] writes for each unit, in the order of the absolute position.
fn expected_positions([x, y, z]: [u32; 3], cube_dim: CubeDim) -> Vec<u32> {
    let (width, height) = (x * cube_dim.x, y * cube_dim.y);
    let mut positions = Vec::new();
    for cube in 0..x * y * z {
        for unit in 0..cube_dim.num_elems() {
            let cube = [cube % x, cube / x % y, cube / (x * y)];
            let unit = [
                unit % cube_dim.x,
                unit / cube_dim.x % cube_dim.y,
                unit / (cube_dim.x * cube_dim.y),
            ];
            let at = [
                cube[0] * cube_dim.x + unit[0],
                cube[1] * cube_dim.y + unit[1],
                cube[2] * cube_dim.z + unit[2],
            ];
            positions.push(at[0] + width * (at[1] + height * at[2]));
        }
    }
    positions
}

#[test]
fn every_unit_runs_once_at_its_position() {
    let client = client();
    for (grid, cube_dim, len) in launches() {
        let runs = zeros(&client, len);
        let positions = zeros(&client, len);
        record_unit::launch(
            &client,
            count(grid),
            cube_dim,
            arg(&runs, len),
            arg(&positions, len),
        );
        assert_eq!(read(&client, runs), vec![1; len], "{grid:?} {cube_dim:?}");
        let expected = expected_positions(grid, cube_dim);
        assert_eq!(read(&client, positions), expected, "{grid:?} {cube_dim:?}");
    }
}

#[test]
fn every_unit_meets_its_cube_at_a_barrier_once() {
    let client = client();
    for (grid, cube_dim, len) in barrier_launches() {
        let units = cube_dim.num_elems();
        let cubes = len / units as usize;
        let runs = zeros(&client, len);
        let arrived = zeros(&client, cubes);
        let seen = zeros(&client, len);
        record_unit_past_barrier::launch(
            &client,
            count(grid),
            cube_dim,
            arg(&runs, len),
            arg(&arrived, cubes),
            arg(&seen, len),
        );
        assert_eq!(read(&client, runs), vec![1; len], "{grid:?} {cube_dim:?}");
        assert_eq!(
            read(&client, seen),
            vec![units; len],
            "{grid:?} {cube_dim:?}"
        );
    }
}

#[test]
fn an_empty_grid_runs_nothing_and_holds_up_nothing() {
    let client = client();
    let len = 64;
    let runs = zeros(&client, len);
    let positions = zeros(&client, len);
    let launch = |grid| {
        record_unit::launch(
            &client,
            count(grid),
            CubeDim::new_1d(8),
            arg(&runs, len),
            arg(&positions, len),
        )
    };
    for empty in [[0, 1, 1], [8, 0, 1], [8, 1, 0]] {
        launch(empty);
    }
    assert_eq!(read(&client, runs.clone()), vec![0; len]);
    launch([8, 1, 1]);
    assert_eq!(read(&client, runs), vec![1; len]);
}

#[test]
fn cubes_of_one_unit_take_turns_in_shared_memory() {
    let client = client();
    let (cubes, terms) = (1000, 64);
    let sums = zeros(&client, cubes);
    sum_in_shared_memory::launch(
        &client,
        CubeCount::new_1d(cubes as u32),
        CubeDim::new_single(),
        arg(&sums, cubes),
        terms,
    );
    let term_sum = (0..terms as u32).sum::<u32>();
    let expected: Vec<u32> = (0..cubes as u32)
        .map(|cube| cube * terms as u32 + term_sum)
        .collect();
    assert_eq!(read(&client, sums), expected);
}

#[test]
fn a_launch_starts_after_the_one_before_it_ended() {
    let client = client();
    let (len, launches) = (4096, 24);
    let values = zeros(&client, len);
    for _ in 0..launches {
        double_plus_one::launch(
            &client,
            CubeCount::new_1d(len as u32 / 8),
            CubeDim::new_1d(8),
            arg(&values, len),
        );
    }
    assert_eq!(read(&client, values), vec![(1 << launches) - 1; len]);
}

#[test]
fn launches_of_several_threads_all_end() {
    let threads: Vec<_> = (0..8)
        .map(|_| std::thread::spawn(a_launch_starts_after_the_one_before_it_ended))
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
}
