//! Kernels queued by launches on a stream that discards them: they compile
//! together when the queue does, on as many threads as the server compiles on,
//! and then run like any other kernel. The launches that queued them do not
//! run. Gathered instead, they compile on the threads that hold them.

use crate::{self as cubecl};
use alloc::vec::Vec;
use cubecl::prelude::*;
use cubecl_runtime::execution::{StreamMode, StreamModeOverride};
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::server::Handle;

/// Writes a value only this instance of the kernel produces, so each output
/// says which kernel ran.
#[cube(launch)]
pub fn kernel_numbered(out: &mut [u32], #[comptime] number: u32) {
    if ABSOLUTE_POS == 0 {
        out[0] = number * 3 + 1;
    }
}

/// More kernels than one thread compiles at a time, so a server compiling on
/// several threads does.
const KERNELS: u32 = 12;

pub fn test_compiled_kernels_run<R: Runtime>(client: Client) {
    let outputs: Vec<_> = (0..KERNELS)
        .map(|_| client.create_from_slice(u32::as_bytes(&[0])))
        .collect();

    {
        let compile_only = StreamModeOverride::new(StreamMode::Discard, &client);
        for (number, out) in outputs.iter().enumerate() {
            launch_numbered(&client, out, number as u32);
        }
        core::mem::drop(compile_only);
    }
    // A flush compiles nothing: only a launch that executes compiles the queue.
    client.flush().unwrap();

    for out in &outputs {
        let actual = client.read_one(out.clone()).unwrap();
        assert_eq!(u32::from_bytes(&actual), &[0], "a queued launch ran");
    }

    for (number, out) in outputs.iter().enumerate() {
        launch_numbered(&client, out, number as u32);
    }
    for (number, out) in outputs.into_iter().enumerate() {
        let actual = client.read_one(out).unwrap();
        assert_eq!(u32::from_bytes(&actual), &[number as u32 * 3 + 1]);
    }
}

/// Gathered kernels compile on threads of the caller's while the client launches others, run like
/// any other kernel afterwards, and are gathered no more.
pub fn test_gathered_kernels_run<R: Runtime>(client: Client) {
    // Numbers of its own: the kernels of a device are shared by the tests.
    let numbers = 100..100 + KERNELS;
    let outputs: Vec<_> = numbers
        .clone()
        .map(|_| client.create_from_slice(u32::as_bytes(&[0])))
        .collect();
    let launch_all = || {
        for (number, out) in numbers.clone().zip(&outputs) {
            launch_numbered(&client, out, number);
        }
    };

    let ((), batch) = client.gather(launch_all);
    assert_eq!(batch.kernel_count(), KERNELS as usize);
    let compile = || while batch.compile_next() {};
    #[cfg(feature = "std")]
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(compile);
        }
        // Beside them, one of theirs and one of its own.
        let beside = client.create_from_slice(u32::as_bytes(&[0]));
        for number in [numbers.end - 1, numbers.end] {
            launch_numbered(&client, &beside, number);
            let actual = client.read_one(beside.clone()).unwrap();
            assert_eq!(u32::from_bytes(&actual), &[number * 3 + 1]);
        }
    });
    batch.finish();

    for out in &outputs {
        let actual = client.read_one(out.clone()).unwrap();
        assert_eq!(u32::from_bytes(&actual), &[0], "a gathered launch ran");
    }

    let ((), left) = client.gather(launch_all);
    assert_eq!(left.kernel_count(), 0, "every one is loaded");
    launch_all();
    for (number, out) in numbers.zip(outputs) {
        let actual = client.read_one(out).unwrap();
        assert_eq!(u32::from_bytes(&actual), &[number * 3 + 1]);
    }
}

fn launch_numbered(client: &Client, out: &Handle, number: u32) {
    kernel_numbered::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(out.clone(), 1) },
        number,
    );
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_compile {
    () => {
        #[test]
        fn test_compiled_kernels_run() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::compile::test_compiled_kernels_run::<TestRuntime>(client);
        }

        #[test]
        fn test_gathered_kernels_run() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::compile::test_gathered_kernels_run::<TestRuntime>(client);
        }
    };
}
