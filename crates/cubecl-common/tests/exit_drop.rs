//! A process that exits leaks its device services, telling each first, and drops the ones that
//! ask for it.
//!
//! The test runs itself again in a child process that starts one service of each kind and
//! returns, and reads which of them the child dropped or told from what they print.
#![cfg(any(all(target_os = "linux", target_env = "gnu"), target_os = "macos"))]

use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle};
use cubecl_common::device_handle::DeviceHandle;
use std::process::Command;
use std::sync::Arc;

/// Set in the child's environment only.
const CHILD: &str = "CUBECL_TEST_EXIT_DROP_CHILD";

const TEST: &str = "a_service_is_dropped_at_exit_only_when_it_asks";

/// A service that prints its drop and that it is told it leaks, and is dropped at exit when `DROPPED`.
struct Printing<const DROPPED: bool>;

impl<const DROPPED: bool> Printing<DROPPED> {
    fn marker() -> String {
        format!("dropped the service that answers {DROPPED}")
    }

    fn leaking_marker() -> String {
        format!("leaking the service that answers {DROPPED}")
    }
}

impl<const DROPPED: bool> Drop for Printing<DROPPED> {
    fn drop(&mut self) {
        eprintln!("{}", Self::marker());
    }
}

impl<const DROPPED: bool> DeviceService for Printing<DROPPED> {
    fn init(_device_id: DeviceId) -> Self {
        Self
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        Arc::new(())
    }

    fn drops_at_exit() -> bool {
        DROPPED
    }

    fn leaking(&mut self) {
        eprintln!("{}", Self::leaking_marker());
    }
}

#[test]
fn a_service_is_dropped_at_exit_only_when_it_asks() {
    if std::env::var_os(CHILD).is_some() {
        return start_services();
    }
    let output = Command::new(std::env::current_exe().expect("the test binary has a path"))
        .args(["--exact", TEST, "--test-threads=1", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .expect("the child runs");
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(output.status.success(), "the child failed:\n{stderr}");
    assert!(stderr.contains(&Printing::<true>::marker()), "{stderr}");
    assert!(!stderr.contains(&Printing::<false>::marker()), "{stderr}");
    assert!(
        !stderr.contains(&Printing::<true>::leaking_marker()),
        "{stderr}"
    );
    assert!(
        stderr.contains(&Printing::<false>::leaking_marker()),
        "{stderr}"
    );
}

fn start_services() {
    let device_id = DeviceId::new(0, 0);
    DeviceHandle::<Printing<true>>::new(device_id)
        .submit_blocking(|_| ())
        .expect("the service runs");
    DeviceHandle::<Printing<false>>::new(device_id)
        .submit_blocking(|_| ())
        .expect("the service runs");
}
