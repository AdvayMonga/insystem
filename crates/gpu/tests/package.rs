//! Runs on a GPU machine with a built package (an absolute path, since tests run from the crate
//! directory): INSYSTEM_KERNELS=$PWD/kernels/build/sm_90a cargo test -p insystem-gpu.

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use insystem_gpu::KernelPackage;

#[test]
fn package_loads_and_launches() {
    let Ok(dir) = std::env::var("INSYSTEM_KERNELS") else {
        eprintln!("INSYSTEM_KERNELS not set: skipped");
        return;
    };
    let ctx = CudaContext::new(0).unwrap();
    let pkg = KernelPackage::load(&ctx, std::path::Path::new(&dir)).unwrap();
    let stream = ctx.default_stream();
    let n = 1000;
    let a = stream.clone_htod(&vec![1.5f32; n]).unwrap();
    let b = stream.clone_htod(&(0..n).map(|i| i as f32).collect::<Vec<_>>()).unwrap();
    let mut out = stream.alloc_zeros::<f32>(n).unwrap();
    let mut launch = stream.launch_builder(pkg.get("add_f32").unwrap());
    let n32 = n as i32;
    launch.arg(&a).arg(&b).arg(&mut out).arg(&n32);
    unsafe { launch.launch(LaunchConfig::for_num_elems(n as u32)) }.unwrap();
    let got = stream.clone_dtoh(&out).unwrap();
    assert!(got.iter().enumerate().all(|(i, &v)| v == 1.5 + i as f32));
}
