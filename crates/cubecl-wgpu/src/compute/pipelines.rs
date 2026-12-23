//! The half of wgpu's compilation that needs the server: the stores of SPIR-V
//! and WGSL, and the pipelines it hands out.

use alloc::sync::Arc;

use crate::backend::wgsl;
use crate::{AutoRepresentation, CompilerInfo, WgpuCompiledKernel, WgpuCompiler};
use cubecl_core::server::MetadataBindingInfo;
#[cfg(feature = "spirv")]
use cubecl_environment::persistence::Store;
use cubecl_server::compiler::{ArtifactId, ArtifactStore, CompilationError, CompilationTarget};
#[cfg(feature = "spirv")]
use cubecl_server::compiler::{KernelCacheKey, store_compiled};

use super::artifact::{WgpuArtifact, WgpuArtifactCompiler, WgslCacheEntry};

/// What a launch's metadata binding is, as far as the pipeline layout that
/// receives it is concerned: the part of a launch, beyond its kernel, that a
/// pipeline is built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetadataLayout {
    /// The launch passes no metadata, so the layout has no binding for it.
    Absent,
    /// Every value is known when the kernel is compiled; a backend that can
    /// may bind it as a uniform.
    Static,
    /// Part of it is sized at launch, so it is bound as a storage buffer.
    Dynamic,
}

/// The layout `info` is bound with.
impl From<&MetadataBindingInfo> for MetadataLayout {
    fn from(info: &MetadataBindingInfo) -> Self {
        if info.data.is_empty() {
            Self::Absent
        } else if info.dynamic_metadata_offset >= info.data.len() {
            Self::Static
        } else {
            Self::Dynamic
        }
    }
}

/// Builds wgpu pipelines for one device, from the store of the language it
/// takes when that holds the kernel and from [`WgpuArtifactCompiler`] when it
/// does not.
#[derive(Debug)]
pub(crate) struct WgpuPipelines<C> {
    compiler: Arc<WgpuArtifactCompiler<C>>,
    /// WGSL kept between runs, which saves the compilation to WGSL; the
    /// device still builds the pipeline from it.
    wgsl_store: ArtifactStore<WgslCacheEntry>,
    #[cfg(feature = "spirv")]
    spirv_store: Option<Store<KernelCacheKey, cubecl_spirv::SpirvCacheEntry>>,
    /// What the SPIR-V store's keys are scoped by beside the kernel: SPIR-V
    /// compiled for one set of device properties is not valid for another.
    #[cfg(feature = "spirv")]
    properties_hash: u64,
    #[cfg(feature = "spirv")]
    built_by: cubecl_environment::environment::BuildStamp,
}

impl<C> WgpuPipelines<C> {
    /// Pipelines built by `compiler`'s device, with nothing built yet.
    pub fn new(
        compiler: WgpuArtifactCompiler<C>,
        wgsl_store: ArtifactStore<WgslCacheEntry>,
        #[cfg(feature = "spirv")] spirv_store: Option<
            Store<KernelCacheKey, cubecl_spirv::SpirvCacheEntry>,
        >,
        #[cfg(feature = "spirv")] properties_hash: u64,
    ) -> Self {
        Self {
            compiler: Arc::new(compiler),
            wgsl_store,
            #[cfg(feature = "spirv")]
            spirv_store,
            #[cfg(feature = "spirv")]
            properties_hash,
            #[cfg(feature = "spirv")]
            built_by: cubecl_environment::environment::BuildStamp::current(),
        }
    }
}

impl<C> WgpuPipelines<C> {
    fn stored_wgsl(&mut self, id: &ArtifactId<MetadataLayout>) -> Option<WgpuArtifact> {
        let entry = self.wgsl_store.take(&id.kernel)?;
        Some(WgpuArtifact {
            entrypoint_name: entry.entrypoint_name,
            source: entry.source,
            lang: "wgsl",
            repr: None,
            bindings: Some(wgsl::bindings(&entry.buffers, id.variant)),
            compiler_info: CompilerInfo::WGSL,
            io: entry.io,
            pipeline: None,
        })
    }

    #[cfg(feature = "spirv")]
    fn stored_spirv(&mut self, id: &ArtifactId<MetadataLayout>) -> Option<WgpuArtifact> {
        use crate::{ParamsTransfer, backend::vulkan};

        let key =
            KernelCacheKey::new(&id.kernel, self.built_by).in_variant(self.properties_hash.into());
        let entry = self.spirv_store.as_mut()?.remove(&key)?;
        log::trace!("Using SPIR-V cache");

        let params_transfer = match entry.kernel.immediate_size {
            Some(_) => ParamsTransfer::Immediate,
            None => ParamsTransfer::Uniform,
        };
        Some(WgpuArtifact {
            entrypoint_name: entry.entrypoint_name,
            // SPIR-V reaches the device as an assembled module, never as text.
            source: String::new(),
            lang: "spv",
            io: entry.kernel.io.clone().map(Arc::from),
            bindings: Some(vulkan::bindings(&entry.kernel)),
            repr: Some(AutoRepresentation::SpirV(entry.kernel)),
            compiler_info: CompilerInfo::Vulkan { params_transfer },
            pipeline: None,
        })
    }

    #[cfg(feature = "spirv")]
    fn store_spirv(
        &mut self,
        id: &ArtifactId<MetadataLayout>,
        entry: cubecl_spirv::SpirvCacheEntry,
    ) -> bool {
        let Some(store) = self.spirv_store.as_mut() else {
            return false;
        };
        let key =
            KernelCacheKey::new(&id.kernel, self.built_by).in_variant(self.properties_hash.into());
        store_compiled(store, key, entry)
    }
}

impl<C: WgpuCompiler> CompilationTarget for WgpuPipelines<C> {
    type Compiler = WgpuArtifactCompiler<C>;
    type Loaded = WgpuCompiledKernel;

    fn compiler(&self) -> &Arc<WgpuArtifactCompiler<C>> {
        &self.compiler
    }

    fn persists(&self) -> bool {
        self.wgsl_store.persists()
    }

    fn stored(&mut self, id: &ArtifactId<MetadataLayout>) -> Option<WgpuArtifact> {
        #[cfg(feature = "spirv")]
        if let Some(artifact) = self.stored_spirv(id) {
            return Some(artifact);
        }
        self.stored_wgsl(id)
    }

    /// The pipeline finalizing built, or, for an artifact read from the
    /// store, the one built now.
    fn load(
        &mut self,
        id: &ArtifactId<MetadataLayout>,
        artifact: &WgpuArtifact,
    ) -> Result<WgpuCompiledKernel, CompilationError> {
        match &artifact.pipeline {
            Some(pipeline) => Ok(pipeline.clone()),
            None => self.compiler.build(id, artifact),
        }
    }

    /// A shader that came precompiled, and Metal's text, are not stored.
    fn store(
        &mut self,
        id: &ArtifactId<MetadataLayout>,
        artifact: WgpuArtifact,
        _source: Option<&str>,
    ) -> bool {
        match artifact.repr {
            Some(AutoRepresentation::Wgsl(repr)) => {
                let entry = WgslCacheEntry {
                    entrypoint_name: artifact.entrypoint_name,
                    source: artifact.source,
                    buffers: repr.buffers,
                    io: artifact.io,
                };
                self.wgsl_store.keep(&id.kernel, entry, None)
            }
            #[cfg(feature = "spirv")]
            Some(AutoRepresentation::SpirV(kernel)) => self.store_spirv(
                id,
                cubecl_spirv::SpirvCacheEntry::new(artifact.entrypoint_name, kernel),
            ),
            #[cfg(feature = "msl")]
            Some(AutoRepresentation::Msl(_)) => false,
            None => false,
        }
    }
}
