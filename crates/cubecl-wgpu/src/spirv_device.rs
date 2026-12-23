/// A Vulkan device known to enable everything the SPIR-V compiler uses.
///
/// Vulkan tells what an adapter supports, never what a device turned on, and wgpu's own
/// [`request_device`](wgpu::Adapter::request_device) turns on less than SPIR-V kernels need. So
/// whoever opens the device states it: [`WgpuSetup::request`](crate::WgpuSetup::request) does for
/// the devices it opens, and [`assume_enabled`](Self::assume_enabled) for any other.
#[derive(Clone, Debug)]
pub struct SpirvDevice {
    device: wgpu::Device,
}

impl SpirvDevice {
    /// States that `device` runs SPIR-V kernels.
    ///
    /// # Safety
    ///
    /// `device` is a Vulkan device opened with every extension and feature the SPIR-V compiler
    /// uses that its adapter supports, as `vulkan::try_request_vulkan_device` opens one.
    pub unsafe fn assume_enabled(device: &wgpu::Device) -> Self {
        Self {
            device: device.clone(),
        }
    }

    /// Whether this is `device`, or a clone of it. Another device on the same adapter is not.
    pub fn is(&self, device: &wgpu::Device) -> bool {
        self.device == *device
    }
}
