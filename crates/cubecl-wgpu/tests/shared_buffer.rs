//! One launch may read one part of an allocation and write another.
//!
//! wgpu and WebGPU refuse a dispatch that binds a buffer read-only in one place and writable in
//! another. Where pools share pages any two allocations may be one buffer; under
//! `exclusive-memory-only`, and so in a browser, only two parts of one allocation are, which this
//! test binds. Run it with that feature and without.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::WgpuRuntime;

/// Values in each part: its bytes are a multiple of the largest offset alignment a device asks
/// for, 256.
const PART_LEN: usize = 64;

#[cube(launch_unchecked)]
fn double(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 2;
    }
}

#[test]
fn a_launch_reads_one_part_of_an_allocation_and_writes_another() {
    let client = <WgpuRuntime>::client(&Default::default());
    let values: Vec<u32> = (0..2 * PART_LEN as u32).collect();
    let whole = client.create_from_slice(u32::as_bytes(&values));
    let part_bytes = (PART_LEN * size_of::<u32>()) as u64;
    let input = whole.clone().offset_end(part_bytes);
    let output = whole.clone().offset_start(part_bytes);

    unsafe {
        double::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(PART_LEN as u32),
            BufferArg::from_raw_parts(input, PART_LEN),
            BufferArg::from_raw_parts(output, PART_LEN),
        );
    }

    let bytes = client.read_one(whole).expect("the launch is accepted");
    let (read, written) = u32::from_bytes(&bytes).split_at(PART_LEN);
    assert_eq!(read, &values[..PART_LEN]);
    let doubled: Vec<u32> = read.iter().map(|value| value * 2).collect();
    assert_eq!(written, doubled);
}
