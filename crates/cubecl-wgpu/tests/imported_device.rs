//! A device an application opened runs the compiler it was opened for, and reports what it turned
//! on rather than what its adapter offers.
#![cfg(not(target_family = "wasm"))]

use cubecl_common::profile::TimingMethod;
use cubecl_core::client::Client;
use cubecl_environment::future::block_on;
use cubecl_ir::{ElemType, FloatKind, features::Plane};
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::{RuntimeOptions, WgpuRuntime, WgpuSetup, init_device, wgpu};

/// An adapter with its instance, which every setup keeps together.
type Card = (wgpu::Instance, wgpu::Adapter);

fn card_on(backends: wgpu::Backends) -> Card {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("an adapter on the backend");
    (instance, adapter)
}

/// The setup of a device wgpu opens by itself, with `features` and `limits` and nothing more.
fn plain_setup(
    (instance, adapter): Card,
    features: wgpu::Features,
    limits: wgpu::Limits,
) -> WgpuSetup {
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: limits,
        ..Default::default()
    }))
    .expect("a device on the adapter");
    WgpuSetup {
        backend: adapter.get_info().backend,
        instance,
        adapter,
        device,
        queue,
        spirv: None,
    }
}

/// The client of a device opened with no feature and wgpu's default limits.
fn least_client() -> Client {
    let setup = plain_setup(
        card_on(wgpu::Backends::PRIMARY),
        wgpu::Features::empty(),
        wgpu::Limits::default(),
    );
    <WgpuRuntime>::client(&init_device(setup, RuntimeOptions::default()))
}

fn requested_setup(backends: wgpu::Backends) -> WgpuSetup {
    let (instance, adapter) = card_on(backends);
    block_on(WgpuSetup::request(instance, adapter)).expect("a device on the adapter")
}

#[test]
fn a_device_without_f16_reports_none() {
    let f16 = ElemType::Float(FloatKind::F16);

    assert!(!least_client().properties().supports_type(f16));
}

#[test]
fn a_device_without_subgroups_reports_none() {
    assert!(!least_client().features().plane.contains(Plane::Ops));
}

#[test]
fn a_device_without_timestamps_is_timed_by_the_host() {
    let method = least_client().properties().timing_method;

    assert_eq!(method, TimingMethod::System);
}

#[test]
fn a_device_reports_the_limits_it_was_opened_with() {
    let opened_with = wgpu::Limits::default().max_compute_invocations_per_workgroup;
    let reported = least_client().properties().hardware.max_units_per_cube;

    assert_eq!(reported, opened_with);
}

/// So a device `CubeCL` opens reports all its adapter does. Memory the host maps in place is the
/// one feature left off, and no client reports it.
#[test]
fn a_requested_device_turns_on_all_its_adapter_offers() {
    let setup = requested_setup(wgpu::Backends::PRIMARY);
    let offered = (setup.adapter.features()).difference(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);

    assert_eq!(setup.device.features(), offered);
}

/// Vulkan tells what an adapter supports, never what a device turned on, and SPIR-V on a device
/// that lacks what it uses is undefined behaviour a driver may well run. So the setup states it.
#[cfg(feature = "spirv")]
mod compiler {
    use super::*;
    use cubecl_core as cubecl;
    use cubecl_core::{prelude::*, server::Handle};
    use cubecl_wgpu::{SpirvDevice, vulkan};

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

    /// A plain device with all its adapter offers but what wgpu calls experimental.
    fn full_setup(card: Card) -> WgpuSetup {
        let features = (card.1.features()).difference(wgpu::Features::all_experimental_mask());
        let limits = card.1.limits();
        plain_setup(card, features, limits)
    }

    #[test]
    fn a_plain_device_runs_wgsl() {
        let setup = full_setup(card_on(wgpu::Backends::VULKAN));

        assert_eq!(runtime_of(setup), "wgpu<wgsl-vulkan>");
    }

    /// Without passthrough shaders the device refuses SPIR-V, so a kernel its caller's thread
    /// compiled to it would fail its launch.
    #[test]
    fn a_plain_device_runs_what_its_caller_compiles() {
        let setup = plain_setup(
            card_on(wgpu::Backends::VULKAN),
            wgpu::Features::empty(),
            wgpu::Limits::default(),
        );
        let client = <WgpuRuntime>::client(&init_device(setup, RuntimeOptions::default()));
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
        let setup = requested_setup(wgpu::Backends::VULKAN);

        assert_eq!(runtime_of(setup), "wgpu<spirv>");
    }

    /// `..first` copies the statement along with the handles, but it is about the first device.
    #[test]
    fn a_statement_about_another_device_is_none() {
        let first = requested_setup(wgpu::Backends::VULKAN);
        let plain = full_setup((first.instance.clone(), first.adapter.clone()));
        let setup = WgpuSetup {
            device: plain.device,
            queue: plain.queue,
            ..first
        };

        assert_eq!(runtime_of(setup), "wgpu<wgsl-vulkan>");
    }

    #[test]
    fn a_device_its_maker_vouches_for_runs_spirv() {
        let (instance, adapter) = card_on(wgpu::Backends::VULKAN);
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
}
