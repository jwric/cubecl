#[cfg(not(target_family = "wasm"))]
mod _impl {
    use crate::compute::device_poison::PoisonWatch;
    use std::thread::JoinHandle;

    #[derive(Debug)]
    pub struct WgpuPoll {
        active_handle: std::sync::Arc<()>,
        cancel_sender: std::sync::mpsc::Sender<()>,
        /// Taken only by the drop, which joins it.
        poll_thread: Option<JoinHandle<()>>,
    }

    impl WgpuPoll {
        pub fn new(device: wgpu::Device, queue: wgpu::Queue, poison: PoisonWatch) -> Self {
            let active_handle = std::sync::Arc::new(());
            let thread_check = active_handle.clone();

            let (cancel_sender, cancel_receiver) = std::sync::mpsc::channel();
            let poll_thread = std::thread::spawn(move || {
                loop {
                    // Check whether the WgpuPoll, this thread, and something else is holding
                    // a handle. A lost device has nothing left to complete.
                    if std::sync::Arc::strong_count(&thread_check) > 2 && !poison.is_poisoned() {
                        if let Err(e) = poison.wait_unless_lost(&device, &queue, None)
                            && !poison.is_poisoned()
                        {
                            log::warn!("wgpu: waiting on the device failed during sync. ({e})")
                        }
                    } else {
                        // Do not cancel thread while someone still needs to poll.
                        if cancel_receiver.try_recv().is_ok() {
                            break;
                        }

                        std::thread::park();
                    }
                    std::thread::yield_now();
                }
            });

            Self {
                active_handle,
                cancel_sender,
                poll_thread: Some(poll_thread),
            }
        }

        /// Get a handle, as long as it's alive the polling will be active.
        ///
        /// Only a callback of submitted work may hold it, since the drop waits for every handle:
        /// a future would keep it for as long as its caller leaves it unawaited.
        pub fn start_polling(&self) -> std::sync::Arc<()> {
            let handle = self.active_handle.clone();
            self.unpark();
            handle
        }

        fn unpark(&self) {
            if let Some(poll_thread) = &self.poll_thread {
                poll_thread.thread().unpark();
            }
        }
    }

    impl Drop for WgpuPoll {
        /// Waits for the thread, which holds the device: the device's last owner destroys it, so
        /// a thread left to end on its own could still be doing that after a release returned, or
        /// as the process exits. The wait is over once the submitted work is done or the device
        /// is lost.
        fn drop(&mut self) {
            // Refused by a thread that already ended, on a panic the join reports.
            let _ = self.cancel_sender.send(());
            self.unpark();
            if let Some(poll_thread) = self.poll_thread.take()
                && poll_thread.join().is_err()
            {
                log::warn!("wgpu: the polling thread panicked");
            }
        }
    }
}

// On Wasm, the browser handles the polling loop, so we don't need anything.
#[cfg(target_family = "wasm")]
mod _impl {
    use crate::compute::device_poison::PoisonWatch;

    #[derive(Debug)]
    pub struct WgpuPoll {}
    impl WgpuPoll {
        pub fn new(_device: wgpu::Device, _queue: wgpu::Queue, _poison: PoisonWatch) -> Self {
            Self {}
        }
        pub fn start_polling(&self) -> alloc::sync::Arc<()> {
            alloc::sync::Arc::new(())
        }
    }
}

pub(crate) use _impl::*;
