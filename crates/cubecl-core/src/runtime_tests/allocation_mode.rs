//! Allocation modes set by a thread that has not run anything on the device yet.
//!
//! A mode belongs to a stream, and a thread's stream is only created by its first
//! operation. A mode set before then still applies to that first operation, and nested
//! windows stack as they do on a stream that already exists.

use crate::MemoryScope;
use cubecl_runtime::{client::Client, runtime::Runtime};

const SIZE: usize = 1024;

/// A thread whose first allocation happens inside a persistent window allocates in the
/// persistent pool, and allocates outside of it again once the window closes.
pub fn a_new_threads_first_allocation_honors_its_allocation_mode<R: Runtime>(client: Client) {
    std::thread::spawn(move || {
        let persistent = client.memory_persistent_allocation((), |_| client.empty(SIZE));
        let after_window = client.empty(SIZE);

        let report = client.memory_report(MemoryScope::CurrentStream);
        let stream = report
            .streams
            .first()
            .expect("the thread's stream should exist once it allocated");
        assert_eq!(
            stream.pools.persistent.usage.allocation_count, 1,
            "the allocation made inside the window, and only that one, is persistent"
        );
        assert!(
            stream.pools.persistent.usage.in_use_bytes >= SIZE as u64,
            "the persistent allocation holds its bytes"
        );
        drop((persistent, after_window));
    })
    .join()
    .expect("the allocation-mode test thread panicked");
}

/// Windows nested on a stream that has not run anything yet keep the outer window open when
/// an inner one closes, so the allocation made after the inner windows is still persistent.
/// Like the test above, it assumes the new thread's stream slot is unused.
pub fn nested_windows_on_a_new_stream_keep_the_outer_window<R: Runtime>(client: Client) {
    std::thread::spawn(move || {
        let weights = client.memory_persistent_allocation((), |_| {
            let inner = client.memory_persistent_allocation((), |_| client.empty(SIZE));
            (inner, client.empty(SIZE))
        });

        let report = client.memory_report(MemoryScope::CurrentStream);
        let stream = report
            .streams
            .first()
            .expect("the thread's stream should exist once it allocated");
        assert_eq!(
            stream.pools.persistent.usage.allocation_count, 2,
            "both allocations made inside the outer window are persistent"
        );
        drop(weights);
    })
    .join()
    .expect("the allocation-mode test thread panicked");
}

/// A stream's own cleanup empties its pools and leaves the page another stream freed where that
/// stream's next allocation finds it. Like the tests above, it assumes both threads' stream slots
/// are unused.
pub fn a_streams_cleanup_leaves_the_other_streams_pools<R: Runtime>(client: Client) {
    fn reserved_bytes(client: &Client) -> u64 {
        let report = client.memory_report(MemoryScope::CurrentStream);
        let pools = report.streams.iter().map(|it| it.pools.usage());
        pools.map(|it| it.reserved_bytes).sum()
    }
    std::thread::spawn(move || {
        drop(client.empty(SIZE));
        let kept = reserved_bytes(&client);
        let other = client.clone();
        let left = std::thread::spawn(move || {
            drop(other.empty(SIZE));
            other
                .stream_memory_cleanup()
                .expect("no stream records a graph");
            reserved_bytes(&other)
        });
        let left = left.join().expect("the other stream's thread panicked");

        assert!(kept > 0, "a freed allocation stays in its stream's pools");
        assert_eq!(left, 0, "the stream cleaned up holds nothing");
        assert_eq!(reserved_bytes(&client), kept, "the other one keeps its own");
    })
    .join()
    .expect("the cleanup test thread panicked");
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_allocation_mode {
    () => {
        mod allocation_mode {
            use super::*;

            #[cfg(not(target_family = "wasm"))]
            #[$crate::runtime_tests::test_log::test]
            fn a_new_threads_first_allocation_honors_its_allocation_mode() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::allocation_mode::a_new_threads_first_allocation_honors_its_allocation_mode::<
                    TestRuntime,
                >(client);
            }

            #[cfg(not(target_family = "wasm"))]
            #[$crate::runtime_tests::test_log::test]
            fn nested_windows_on_a_new_stream_keep_the_outer_window() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::allocation_mode::nested_windows_on_a_new_stream_keep_the_outer_window::<
                    TestRuntime,
                >(client);
            }

            #[cfg(not(target_family = "wasm"))]
            #[$crate::runtime_tests::test_log::test]
            fn a_streams_cleanup_leaves_the_other_streams_pools() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::allocation_mode::a_streams_cleanup_leaves_the_other_streams_pools::<
                    TestRuntime,
                >(client);
            }
        }
    };
}
