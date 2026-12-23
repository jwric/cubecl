//! A device an application opened runs the compiler it was opened for.
//!
//! Vulkan tells what an adapter supports, never what a device turned on, and SPIR-V on a device
//! that lacks what it uses is undefined behaviour a driver may well run. So the setup states it.
#![cfg(all(feature = "spirv", not(target_family = "wasm")))]

use cubecl_core as cubecl;
use cubecl_core::{client::Client, prelude::*, server::Handle};
use cubecl_environment::future::block_on;
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::{RuntimeOptions, SpirvDevice, WgpuRuntime, WgpuSetup, init_device, vulkan, wgpu};

const UNIT_COUNT: usize = 8;

#[cube(launch_unchecked)]
fn double(values: &mut [u32]) {
    if ABSOLUTE_POS < values.len() {
        values[ABSOLUTE_POS] *= 2;
    }
}

/// The compiler `setup` runs, by the name its runtime takes, once a kernel ran under it.
fn runtime_of(setup: WgpuSetup) -> &'static str {
    let client = <WgpuRuntime>::client(&init_device(setup, RuntimeOptions::default()));
    assert_doubles(&client);
    client.name()
}

#[track_caller]
fn assert_doubles(client: &Client) {
    let values: Vec<u32> = (0..UNIT_COUNT as u32).collect();
    let handle = client.create_from_slice(u32::as_bytes(&values));
    launch_double(client, &handle);

    let bytes = client.read_one(handle).expect("the launch is accepted");
    let doubled: Vec<u32> = values.iter().map(|value| value * 2).collect();
    assert_eq!(u32::from_bytes(&bytes), doubled);
}

fn launch_double(client: &Client, values: &Handle) {
    unsafe {
        double::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(UNIT_COUNT as u32),
            BufferArg::from_raw_parts(values.clone(), UNIT_COUNT),
        );
    }
}

fn vulkan_adapter() -> (wgpu::Instance, wgpu::Adapter) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("a Vulkan adapter");
    (instance, adapter)
}

/// The device wgpu opens by itself, with every feature it can turn on.
fn plain_device(adapter: &wgpu::Adapter) -> (wgpu::Device, wgpu::Queue) {
    let features = (adapter.features()).difference(wgpu::Features::all_experimental_mask());
    device_with(adapter, features)
}

fn device_with(
    adapter: &wgpu::Adapter,
    required_features: wgpu::Features,
) -> (wgpu::Device, wgpu::Queue) {
    let wanted = wgpu::DeviceDescriptor {
        required_features,
        required_limits: adapter.limits(),
        ..Default::default()
    };
    block_on(adapter.request_device(&wanted)).expect("a device on the adapter")
}

/// The setup of a device wgpu opens by itself, which states nothing about it.
fn plain_setup(
    (instance, adapter): (wgpu::Instance, wgpu::Adapter),
    (device, queue): (wgpu::Device, wgpu::Queue),
) -> WgpuSetup {
    WgpuSetup {
        instance,
        adapter,
        device,
        queue,
        backend: wgpu::Backend::Vulkan,
        spirv: None,
    }
}

#[test]
fn a_plain_device_runs_wgsl() {
    let card = vulkan_adapter();
    let opened = plain_device(&card.1);

    assert_eq!(runtime_of(plain_setup(card, opened)), "wgpu<wgsl-vulkan>");
}

/// Without passthrough shaders the device refuses SPIR-V, so a kernel its caller's thread compiled
/// to it would fail its launch.
#[test]
fn a_plain_device_runs_what_its_caller_compiles() {
    let card = vulkan_adapter();
    let opened = device_with(&card.1, wgpu::Features::empty());
    let device = init_device(plain_setup(card, opened), RuntimeOptions::default());
    let client = <WgpuRuntime>::client(&device);
    let values = client.empty(UNIT_COUNT * size_of::<u32>());

    let ((), batch) = client.gather(|| launch_double(&client, &values));
    assert_eq!(batch.kernel_count(), 1);
    std::thread::scope(|scope| {
        scope.spawn(|| batch.finish());
    });

    assert_doubles(&client);
}

#[test]
fn a_requested_device_runs_spirv() {
    let (instance, adapter) = vulkan_adapter();
    let setup = block_on(WgpuSetup::request(instance, adapter)).expect("a device on the adapter");

    assert_eq!(runtime_of(setup), "wgpu<spirv>");
}

/// `..first` copies the statement along with the handles, but it is about the first device.
#[test]
fn a_statement_about_another_device_is_none() {
    let (instance, adapter) = vulkan_adapter();
    let first = block_on(WgpuSetup::request(instance, adapter)).expect("a device on the adapter");
    let (device, queue) = plain_device(&first.adapter);
    let setup = WgpuSetup {
        device,
        queue,
        ..first
    };

    assert_eq!(runtime_of(setup), "wgpu<wgsl-vulkan>");
}

#[test]
fn a_device_its_maker_vouches_for_runs_spirv() {
    let (instance, adapter) = vulkan_adapter();
    let (device, queue) = block_on(vulkan::try_request_vulkan_device(&adapter))
        .expect("a device on the adapter")
        .expect("an adapter with what SPIR-V needs");
    // SAFETY: `try_request_vulkan_device` opened it for SPIR-V.
    let spirv = Some(unsafe { SpirvDevice::assume_enabled(&device) });
    let setup = WgpuSetup {
        instance,
        adapter,
        device,
        queue,
        backend: wgpu::Backend::Vulkan,
        spirv,
    };

    assert_eq!(runtime_of(setup), "wgpu<spirv>");
}
