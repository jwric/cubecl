use super::{Client, call::answer_or_closed};
use crate::execution::{StreamMode, StreamModeOverride};
use crate::server::{GatheredKernel, GatheredStep, Server, ServerError};
use alloc::vec::Vec;
use cubecl_common::device_handle::DeviceHandle;
use cubecl_environment::sync::{AtomicUsize, Ordering};

/// The kernels some work launches, to be compiled on the threads of whoever holds it while the
/// device goes on with other work: what [`Client::gather`] answers.
///
/// # Guarantees
///
/// - A kernel compiles on the thread that calls [`compile_next`](Self::compile_next). The device
///   is asked only for what it alone can do, reading and writing the compilation store and
///   loading what was compiled, one kernel at a time between its other tasks.
/// - No kernel compiles twice, whoever asks for it: a launch of one not started yet compiles it
///   and the batch skips it, a launch of one being compiled waits for that kernel alone, and a
///   kernel several batches gathered compiles for all of them.
/// - A kernel that fails to compile reports it when it is launched, as if its launch had
///   compiled it.
/// - Dropped, it leaves the kernels not started as if they had never been gathered.
#[must_use = "gathered kernels compile only where `compile_next` is called"]
pub struct KernelBatch {
    device: DeviceHandle<dyn Server>,
    kernels: Vec<GatheredKernel>,
    /// The next kernel no thread took.
    next: AtomicUsize,
}

impl KernelBatch {
    /// The kernels `work` launches on `client`'s stream.
    pub(super) fn gathered<R>(client: &Client, work: impl FnOnce() -> R) -> (R, Self) {
        let gathering = StreamModeOverride::new(StreamMode::Gather, client);
        let returned = work();
        core::mem::drop(gathering);
        let stream_id = client.stream_id();
        let taken = client
            .device()
            .submit_blocking(move |server| Ok(server.take_gathered(stream_id)));
        // A closed device compiles nothing more, so it leaves nothing to do.
        let taken: Result<_, ServerError> = answer_or_closed(taken);
        let batch = Self {
            device: client.device().clone(),
            kernels: taken.unwrap_or_default(),
            next: AtomicUsize::new(0),
        };
        (returned, batch)
    }

    /// Kernels gathered: those the device had not loaded.
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }

    /// Compiles the next kernel no thread took, on the calling thread, in the order they were
    /// gathered; returns whether there was one, once a launch of it compiles nothing.
    ///
    /// Several threads may call it at once, each for a kernel of its own.
    ///
    /// Nothing is left once the device closes, as the process exits.
    pub fn compile_next(&self) -> bool {
        let next = self.next.fetch_add(1, Ordering::Relaxed);
        match self.kernels.get(next) {
            Some(kernel) => self.obtain(kernel),
            None => false,
        }
    }

    /// Compiles every kernel no thread took and waits for those other threads are compiling: a
    /// launch of any of them then compiles nothing.
    pub fn finish(&self) {
        while self.compile_next() {}
        for kernel in &self.kernels {
            self.obtain(kernel);
        }
    }
}

impl KernelBatch {
    /// Takes `kernel` up to its load, or to its failure; returns whether the device was still
    /// open to do it.
    fn obtain(&self, kernel: &GatheredKernel) -> bool {
        loop {
            let step: Result<_, ServerError> = answer_or_closed(
                self.device
                    .submit_blocking(|server| Ok(server.advance_gathered(kernel))),
            );
            match step {
                Ok(GatheredStep::Compile) => kernel.compile(),
                Ok(GatheredStep::Wait) => kernel.wait(),
                Ok(GatheredStep::Done) => return true,
                Err(_) => return false,
            }
        }
    }
}

impl core::fmt::Debug for KernelBatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("KernelBatch")
            .field("kernel_count", &self.kernels.len())
            .field("next", &self.next)
            .finish_non_exhaustive()
    }
}
