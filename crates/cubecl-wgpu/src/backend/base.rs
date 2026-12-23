use super::wgsl;
use crate::{AutoRepresentationRef, SpirvDevice, WgpuSetup};
use cubecl_core::WgpuCompilationOptions;
use cubecl_ir::features::{EmulatedInstruction, Features};
use cubecl_ir::{DeviceProperties, PhysicalDevice};
use cubecl_server::compiler::CompilationError;
use wgpu::{Adapter, Device, Queue};

#[cfg(feature = "spirv")]
use super::vulkan;

#[cfg(all(feature = "msl", target_os = "macos"))]
use super::metal;

#[cfg(windows)]
use super::dx12;

#[cfg(target_vendor = "apple")]
use super::metal_card;

/// What a shader module is built from: the compiler's representation and the
/// source text, reconciled.
///
/// A compiled kernel carries both, and the representation says which the
/// device wants. A precompiled kernel carries only text, so the language it
/// was tagged with decides instead.
pub enum ModuleSource<'a> {
    /// An assembled SPIR-V module, handed to the driver as is.
    #[cfg(feature = "spirv")]
    SpirV(&'a cubecl_spirv::SpirvKernel),
    /// Metal Shading Language text, handed to the driver as is.
    #[cfg(all(feature = "msl", target_os = "macos"))]
    Msl(&'a str),
    /// WGSL text, for naga to compile.
    Wgsl(&'a str),
}

impl<'a> ModuleSource<'a> {
    /// Pairs `repr` with `source`, or, when there is no representation, reads
    /// the language off `lang`, the tag the precompiled kernel was accepted
    /// under.
    pub fn resolve(
        repr: Option<AutoRepresentationRef<'a>>,
        lang: &str,
        source: &'a str,
    ) -> Result<Self, CompilationError> {
        match repr {
            #[cfg(feature = "spirv")]
            Some(AutoRepresentationRef::SpirV(repr)) => Ok(Self::SpirV(repr)),
            Some(AutoRepresentationRef::Wgsl(_)) => Ok(Self::Wgsl(source)),
            #[cfg(feature = "msl")]
            Some(AutoRepresentationRef::Msl(_)) => Self::msl(source),
            None => match lang {
                "wgsl" => Ok(Self::Wgsl(source)),
                "msl" => Self::msl(source),
                other => Err(CompilationError::Generic {
                    reason: format!(
                        "wgpu has no text passthrough for a precompiled `{other}` kernel"
                    ),
                    backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                }),
            },
        }
    }

    #[cfg(all(feature = "msl", target_os = "macos"))]
    fn msl(source: &'a str) -> Result<Self, CompilationError> {
        Ok(Self::Msl(source))
    }

    #[cfg(not(all(feature = "msl", target_os = "macos")))]
    fn msl(_source: &'a str) -> Result<Self, CompilationError> {
        Err(CompilationError::Generic {
            reason: "MSL passthrough is only available on macOS".to_string(),
            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
        })
    }
}

/// Request a device for the compiler this build picks on `adapter`, returning device creation
/// failures.
pub async fn try_request_device(
    adapter: &Adapter,
) -> Result<(Device, Queue, Option<SpirvDevice>), crate::WgpuInitError> {
    if let Some((device, queue)) = request_vulkan_device(adapter).await? {
        // SAFETY: a device `request_vulkan_device` returns was opened for SPIR-V.
        let spirv = unsafe { SpirvDevice::assume_enabled(&device) };
        return Ok((device, queue, Some(spirv)));
    }
    if let Some((device, queue)) = request_metal_device(adapter).await? {
        return Ok((device, queue, None));
    }
    let (device, queue) = wgsl::try_request_device(adapter).await?;
    Ok((device, queue, None))
}

#[cfg(feature = "spirv")]
async fn request_vulkan_device(
    adapter: &Adapter,
) -> Result<Option<(Device, Queue)>, crate::WgpuInitError> {
    if is_vulkan(adapter) {
        vulkan::try_request_vulkan_device(adapter).await
    } else {
        Ok(None)
    }
}

#[cfg(not(feature = "spirv"))]
async fn request_vulkan_device(
    _adapter: &Adapter,
) -> Result<Option<(Device, Queue)>, crate::WgpuInitError> {
    Ok(None)
}

#[cfg(all(feature = "msl", target_os = "macos"))]
async fn request_metal_device(
    adapter: &Adapter,
) -> Result<Option<(Device, Queue)>, crate::WgpuInitError> {
    if is_metal(adapter) {
        metal::try_request_metal_device(adapter).await.map(Some)
    } else {
        Ok(None)
    }
}

#[cfg(not(all(feature = "msl", target_os = "macos")))]
async fn request_metal_device(
    _adapter: &Adapter,
) -> Result<Option<(Device, Queue)>, crate::WgpuInitError> {
    Ok(None)
}

/// Register what kernels on `setup` can use, under the compiler its device was opened for.
pub fn register_features(
    setup: &WgpuSetup,
    props: &mut DeviceProperties,
    comp_options: &mut WgpuCompilationOptions,
) {
    register_polyfilled_instructions(&mut props.features);
    register_hardware(&setup.adapter, props);
    if register_vulkan_features(setup, props, comp_options) {
        return;
    }
    if register_metal_features(setup, props, comp_options) {
        return;
    }
    wgsl::register_wgsl_features(setup.device.features(), props, comp_options);
}

/// What the graphics API states of the card behind `adapter`, true whichever compiler the device
/// runs.
#[cfg_attr(
    not(any(feature = "spirv", all(feature = "msl", target_os = "macos"))),
    expect(unused_variables)
)]
fn register_hardware(adapter: &Adapter, props: &mut DeviceProperties) {
    #[cfg(feature = "spirv")]
    vulkan::register_hardware(adapter, props);
    #[cfg(all(feature = "msl", target_os = "macos"))]
    metal::register_hardware(adapter, props);
}

/// Whether `device` takes native shader code, which both native compilers hand it.
#[cfg(any(feature = "spirv", all(feature = "msl", target_os = "macos")))]
fn takes_native_shaders(device: &Device) -> bool {
    device
        .features()
        .contains(wgpu::Features::PASSTHROUGH_SHADERS)
}

/// The instructions every compiler this runtime picks lowers to a polyfill: SPIR-V, MSL and
/// WGSL have no byte permute, so each lowers it to shifts and masks.
fn register_polyfilled_instructions(features: &mut Features) {
    features
        .emulated_instructions
        .insert(EmulatedInstruction::BytePermute);
}

/// Register the SPIR-V compiler's features, or return `false` for a device not opened for it.
#[cfg(feature = "spirv")]
fn register_vulkan_features(
    setup: &WgpuSetup,
    props: &mut DeviceProperties,
    comp_options: &mut WgpuCompilationOptions,
) -> bool {
    if !is_vulkan(&setup.adapter) {
        return false;
    }
    let stated = (setup.spirv.as_ref()).is_some_and(|spirv| spirv.is(&setup.device));
    if !stated || !takes_native_shaders(&setup.device) {
        log::info!(
            "The Vulkan device was not opened for SPIR-V, so its kernels compile to WGSL. \
             `WgpuSetup::request` opens one for SPIR-V where the adapter supports it."
        );
        return false;
    }
    vulkan::register_vulkan_features(&setup.adapter, props, comp_options)
}

#[cfg(not(feature = "spirv"))]
fn register_vulkan_features(
    _setup: &WgpuSetup,
    _props: &mut DeviceProperties,
    _comp_options: &mut WgpuCompilationOptions,
) -> bool {
    false
}

/// Register the MSL compiler's features, or return `false` for a device that cannot run it. What
/// MSL needs of a device beyond its GPU family is all in the features wgpu reports.
#[cfg(all(feature = "msl", target_os = "macos"))]
fn register_metal_features(
    setup: &WgpuSetup,
    props: &mut DeviceProperties,
    comp_options: &mut WgpuCompilationOptions,
) -> bool {
    is_metal(&setup.adapter)
        && takes_native_shaders(&setup.device)
        && metal::register_metal_features(&setup.adapter, props, comp_options)
}

#[cfg(not(all(feature = "msl", target_os = "macos")))]
fn register_metal_features(
    _setup: &WgpuSetup,
    _props: &mut DeviceProperties,
    _comp_options: &mut WgpuCompilationOptions,
) -> bool {
    false
}

/// The card behind `adapter`, `None` for a software adapter, which is no card at all.
#[cfg_attr(
    not(any(feature = "spirv", windows, target_vendor = "apple")),
    expect(unused_variables)
)]
pub fn physical_device(adapter: &Adapter, info: &wgpu::AdapterInfo) -> Option<PhysicalDevice> {
    if info.device_type == wgpu::DeviceType::Cpu {
        return None;
    }
    let mut physical = PhysicalDevice::default();
    // Metal and WebGPU report a zero vendor rather than none.
    physical.vendor = (info.vendor != 0).then(|| info.vendor.into());
    // wgpu gives a DX12 adapter the address of the first card with its vendor and device id, so
    // identical cards would share one.
    if info.backend == wgpu::Backend::Vulkan {
        physical.pci_address = info.device_pci_bus_id.parse().ok();
    }
    #[cfg(feature = "spirv")]
    if is_vulkan(adapter) {
        vulkan::describe_card(adapter, &mut physical);
    }
    #[cfg(windows)]
    dx12::describe_card(adapter, &mut physical);
    #[cfg(target_vendor = "apple")]
    metal_card::describe_card(adapter, &mut physical);
    Some(physical)
}

/// What the card behind `adapter` can hold at once, as a client on it would
/// report, where its graphics API says so without opening a device: Vulkan
/// does, from its memory heaps.
#[cfg_attr(not(feature = "spirv"), expect(unused_variables))]
pub fn max_memory(adapter: &Adapter) -> Option<u64> {
    #[cfg(feature = "spirv")]
    if let Some(capacity) = vulkan::max_memory(adapter) {
        return Some(capacity);
    }
    None
}

/// The heap a storage buffer of `usage` is bound to, when the device's driver reports a budget
/// for it: only Vulkan does. `vk_storage` says whether the buffer is created through Vulkan
/// directly rather than through wgpu.
#[cfg_attr(not(vulkan_memory), expect(unused_variables))]
pub fn storage_heap(device: &Device, usage: wgpu::BufferUsages, vk_storage: bool) -> Option<u32> {
    #[cfg(vulkan_memory)]
    return super::vulkan_memory::storage_heap(device, usage, vk_storage);
    #[cfg(not(vulkan_memory))]
    None
}

/// What the driver's budget leaves on `heap`, as [`storage_heap`] found it on `device`.
#[cfg_attr(not(vulkan_memory), expect(unused_variables))]
pub fn heap_available(device: &Device, heap: u32) -> Option<u64> {
    #[cfg(vulkan_memory)]
    return super::vulkan_memory::heap_available(device, heap);
    #[cfg(not(vulkan_memory))]
    None
}

#[cfg(feature = "spirv")]
fn is_vulkan(adapter: &Adapter) -> bool {
    unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>().is_some() }
}

#[cfg(all(feature = "msl", target_os = "macos"))]
fn is_metal(adapter: &Adapter) -> bool {
    unsafe { adapter.as_hal::<wgpu::hal::api::Metal>().is_some() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_and_spirv_report_byte_permute_emulated() {
        let mut features = Features::default();
        register_polyfilled_instructions(&mut features);
        assert!(features.instruction_is_emulated(EmulatedInstruction::BytePermute));
    }
}
