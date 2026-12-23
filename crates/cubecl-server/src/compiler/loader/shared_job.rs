//! A kernel compiled off the server's thread: what the loader and the threads compiling it share.

use alloc::boxed::Box;
use alloc::sync::Arc;

use cubecl_environment::sync::Mutex;
use cubecl_runtime::execution::{KernelRegistration, LaunchPurpose};
use cubecl_runtime::server::GatheredCompiler;

use super::{Job, PausedJob, Request};
use crate::compiler::{ArtifactId, CompilationTarget, VariantOf};
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;

/// A gathered kernel, on its way from the store or the compiler to the device.
///
/// It is always in one pair of hands: the server's, which looks it up, loads it and stores it, or
/// a thread's, which compiles it. Whoever takes it leaves nothing for the other to take, so it
/// compiles once.
pub struct SharedJob<T: CompilationTarget> {
    id: ArtifactId<VariantOf<T>>,
    kernel: Box<dyn CubeKernel>,
    compiler: Arc<T::Compiler>,
    logger: Arc<ServerLogger>,
    /// Whether an artifact another kernel finalized from the same source may be reused, which
    /// only the server can look for, between lowering and finalizing.
    reuses: bool,
    holder: Mutex<Holder<T>>,
    /// Told when a thread is done compiling.
    #[cfg(feature = "std")]
    released: std::sync::Condvar,
}

/// Who holds a [`SharedJob`].
enum Holder<T: CompilationTarget> {
    /// Nobody: what was done so far, for the next to go on from.
    Nobody(Box<PausedJob<T>>),
    /// A thread, compiling it.
    Thread,
    /// The server, which is on it now or is done with it.
    Server,
}

/// What the server finds when it asks for a [`SharedJob`] without waiting.
pub enum Taken<T: CompilationTarget> {
    /// The job, the server's from now on.
    Job(Box<PausedJob<T>>),
    /// A thread has it.
    ByThread,
    /// The server took it before.
    ByServer,
}

impl<T: CompilationTarget> SharedJob<T> {
    /// `kernel`, to be compiled as `compiler` does, counted to `registration`.
    pub fn new(
        id: ArtifactId<VariantOf<T>>,
        kernel: Box<dyn CubeKernel>,
        target: &T,
        logger: Arc<ServerLogger>,
        registration: Option<KernelRegistration>,
    ) -> Self {
        let request = Request {
            id: id.clone(),
            kernel: &*kernel,
            registration,
            purpose: LaunchPurpose::running(),
        };
        let paused = Job::<T>::new(request, None).pause();
        Self {
            id,
            compiler: target.compiler().clone(),
            logger,
            reuses: target.persists(),
            holder: Mutex::new(Holder::Nobody(Box::new(paused))),
            #[cfg(feature = "std")]
            released: std::sync::Condvar::new(),
            kernel,
        }
    }

    /// Which artifact it is on its way to.
    pub fn id(&self) -> &ArtifactId<VariantOf<T>> {
        &self.id
    }

    /// The job as `paused` left it.
    pub fn resume(&self, paused: PausedJob<T>) -> Job<'_, T> {
        Job::resumed(self.id.clone(), &*self.kernel, paused)
    }

    /// Takes it for the server, unless a thread has it or the server took it before.
    pub fn take(&self) -> Taken<T> {
        let mut holder = self.holder.lock();
        match core::mem::replace(&mut *holder, Holder::Server) {
            Holder::Nobody(paused) => Taken::Job(paused),
            Holder::Server => Taken::ByServer,
            Holder::Thread => {
                *holder = Holder::Thread;
                Taken::ByThread
            }
        }
    }

    /// Takes it for the server, waiting for the thread that has it; `None` when the server took
    /// it before.
    pub fn claim(&self) -> Option<PausedJob<T>> {
        loop {
            match self.take() {
                Taken::Job(paused) => return Some(*paused),
                Taken::ByServer => return None,
                Taken::ByThread => self.wait(),
            }
        }
    }

    /// Leaves `paused` for a thread to go on from.
    pub fn leave(&self, paused: PausedJob<T>) {
        *self.holder.lock() = Holder::Nobody(Box::new(paused));
    }
}

impl<T: CompilationTarget> SharedJob<T> {
    /// Takes it for the calling thread, when nobody has it and it has something left to compile.
    fn take_for_thread(&self) -> Option<Box<PausedJob<T>>> {
        let mut holder = self.holder.lock();
        match core::mem::replace(&mut *holder, Holder::Thread) {
            Holder::Nobody(paused) if paused.is_to_compile() => Some(paused),
            other => {
                *holder = other;
                None
            }
        }
    }
}

impl<T: CompilationTarget> GatheredCompiler for SharedJob<T> {
    fn compile(&self) {
        let Some(paused) = self.take_for_thread() else {
            return;
        };
        let mut release = Release {
            shared: self,
            paused: None,
        };
        let mut job = self.resume(*paused);
        if job.is_missing() {
            log::debug!(
                target: "cubecl::compilation",
                "Compiling {} beside the device's other work",
                self.kernel.name(),
            );
        }
        job.compile(&self.compiler, &self.logger, self.reuses);
        release.paused = Some(Box::new(job.pause()));
    }

    fn wait(&self) {
        let holder = self.holder.lock();
        #[cfg(feature = "std")]
        {
            let released = self
                .released
                .wait_while(holder, |holder| matches!(holder, Holder::Thread));
            core::mem::drop(released.unwrap_or_else(|poisoned| poisoned.into_inner()));
        }
        // Without `std` nothing blocks, and a thread that compiles is one of an executor that
        // runs on: the caller asks again.
        #[cfg(not(feature = "std"))]
        {
            core::mem::drop(holder);
            core::hint::spin_loop();
        }
    }
}

/// Gives a job back as its thread is done with it, whichever way it ends: a job whose thread
/// unwound is left to the server as one it took, so its launch compiles it anew.
struct Release<'a, T: CompilationTarget> {
    shared: &'a SharedJob<T>,
    paused: Option<Box<PausedJob<T>>>,
}

impl<T: CompilationTarget> Drop for Release<'_, T> {
    fn drop(&mut self) {
        *self.shared.holder.lock() = match self.paused.take() {
            Some(paused) => Holder::Nobody(paused),
            None => Holder::Server,
        };
        #[cfg(feature = "std")]
        self.shared.released.notify_all();
    }
}
