use alloc::sync::Arc;
use core::any::Any;

/// A kernel gathered by [`LaunchMode::Gather`](crate::execution::LaunchMode::Gather), as the
/// threads that compile it hold it.
///
/// Its server says what comes next ([`Server::advance_gathered`](super::Server::advance_gathered)),
/// and the thread that asked does it, off the server's thread, then asks again.
///
/// # Guarantees
///
/// - No function calls the server, so a server may wait for one that runs.
/// - A kernel its server took back, for a launch that needs it or because the server closes, is
///   left alone: [`compile`](Self::compile) then does nothing.
pub trait GatheredCompiler: Any + Send + Sync {
    /// Does what the server left to a thread of the caller's: lowers the kernel, has the driver
    /// compile it, or has it rebuild what the compilation store held.
    fn compile(&self);

    /// Waits until no thread is [compiling](Self::compile) it.
    fn wait(&self);
}

/// A kernel gathered, shared by the server and every batch that gathered it.
pub type GatheredKernel = Arc<dyn GatheredCompiler>;

/// What the thread holding a [`GatheredKernel`] does with it next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatheredStep {
    /// [Compile](GatheredCompiler::compile) it, then ask again.
    Compile,
    /// [Wait](GatheredCompiler::wait) for the thread compiling it, then ask again.
    Wait,
    /// Nothing: a launch finds it loaded, or reports why it failed.
    Done,
}
