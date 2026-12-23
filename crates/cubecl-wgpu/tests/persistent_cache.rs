//! The WGSL a server compiled is read from the store by the next one, which builds the same
//! pipeline from it. A binary of its own: it sets the process's configuration.
#![cfg(not(target_family = "wasm"))]

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_environment::persistence::{CacheConfig, Database};
use cubecl_environment::records::{RecordLevel, Records};
use cubecl_server::compiler::{CompilationOutcome, CompilationRecord};
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::{
    AutoCompiler, AutoGraphicsApi, RuntimeOptions, WgpuDevice, WgpuRuntime, init_device, init_setup,
};

#[cube(launch)]
fn add(output: &mut [u32], input: &[u32], #[comptime] added: u32) {
    if UNIT_POS == 0 {
        output[0] = input[0] + added + output.len() as u32;
    }
}

#[test]
fn a_stored_kernel_runs_as_it_did_when_compiled() {
    let folder = std::env::temp_dir().join(format!("cubecl-wgsl-{}", std::process::id()));
    let mut config = CubeClRuntimeConfig::default();
    config.compilation.cache = true;
    config.environment.path = CacheConfig::Directory(folder.clone());
    config.environment.records.level = RecordLevel::Basic;
    CubeClRuntimeConfig::set(config);
    let options = RuntimeOptions::default;
    let setup = init_setup::<AutoGraphicsApi>(&WgpuDevice::default(), options());

    let results = [(); 2].map(|_| {
        // A server of its own over the same device, with nothing loaded.
        let device = init_device(setup.clone(), options());
        run(&WgpuRuntime::<AutoCompiler>::client(&device))
    });

    let database = Database::open_active().expect("the environment opens");
    let records = Records::new(&database).read::<CompilationRecord>();
    let outcomes: Vec<_> = records.iter().map(|it| it.record.outcome).collect();
    assert_eq!(results, [44, 44]);
    assert_eq!(
        outcomes,
        [CompilationOutcome::Compiled, CompilationOutcome::Loaded]
    );
    let _ = std::fs::remove_dir_all(folder);
}

fn run(client: &Client) -> u32 {
    let input = client.create_from_slice(u32::as_bytes(&[33]));
    let output = client.create_from_slice(u32::as_bytes(&[0]));
    add::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
        unsafe { BufferArg::from_raw_parts(input, 1) },
        10,
    );
    u32::from_bytes(&client.read_one_unchecked(output))[0]
}
