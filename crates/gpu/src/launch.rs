//! Kernel launches: arguments by value, a grid and block size per launch, and optionally
//! programmatic dependent launch (PDL).
//!
//! A kernel launched with `pdl` may start before the kernel queued ahead of it on the stream has
//! finished: it runs up to its `griddepcontrol.wait`, and continues once the earlier kernel ends
//! or signals `griddepcontrol.launch_dependents`. Such a kernel must wait before it reads or
//! writes anything the earlier kernel touches.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::sys::{cuLaunchKernelEx, CUlaunchAttribute, CUlaunchAttributeID, CUlaunchConfig};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

/// A launch's grid, threads per block, and whether it is a programmatic dependent launch.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub grid: (u32, u32, u32),
    pub block: u32,
    pub pdl: bool,
}

impl Shape {
    /// `n` blocks of `block` threads.
    pub fn blocks(n: u32, block: u32) -> Self {
        Self { grid: (n, 1, 1), block, pdl: false }
    }

    pub fn pdl(self) -> Self {
        Self { pdl: true, ..self }
    }
}

/// A kernel and its arguments, in the kernel's parameter order.
pub struct Launch<'a> {
    stream: &'a Arc<CudaStream>,
    func: &'a CudaFunction,
    /// Each argument in the low bytes of one word.
    args: Vec<u64>,
}

/// Starts a launch of `func` on `stream`.
pub fn kernel<'a>(stream: &'a Arc<CudaStream>, func: &'a CudaFunction) -> Launch<'a> {
    Launch { stream, func, args: Vec::with_capacity(16) }
}

impl Launch<'_> {
    /// A device buffer the kernel reads.
    pub fn ptr<T>(mut self, s: &CudaSlice<T>) -> Self {
        let (p, _sync) = s.device_ptr(self.stream);
        self.args.push(p);
        self
    }

    /// A device buffer the kernel writes.
    pub fn ptr_mut<T>(mut self, s: &mut CudaSlice<T>) -> Self {
        let (p, _sync) = s.device_ptr_mut(self.stream);
        self.args.push(p);
        self
    }

    /// A null pointer.
    pub fn null(mut self) -> Self {
        self.args.push(0);
        self
    }

    pub fn int(mut self, v: i32) -> Self {
        self.args.push(u64::from(v as u32));
        self
    }

    pub fn float(mut self, v: f32) -> Self {
        self.args.push(u64::from(v.to_bits()));
        self
    }

    /// Queues the kernel on the stream.
    ///
    /// # Safety
    /// The arguments must match the kernel's parameters in number, order and type, and the
    /// buffers must stay allocated until the kernel has run.
    pub unsafe fn run(mut self, shape: Shape) -> anyhow::Result<()> {
        self.stream.context().bind_to_thread()?;
        let mut params: Vec<*mut c_void> = self.args.iter_mut().map(|a| a as *mut u64 as *mut c_void).collect();
        let mut attr: CUlaunchAttribute = std::mem::zeroed();
        attr.id = CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
        let config = CUlaunchConfig {
            gridDimX: shape.grid.0,
            gridDimY: shape.grid.1,
            gridDimZ: shape.grid.2,
            blockDimX: shape.block,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            hStream: self.stream.cu_stream(),
            attrs: &mut attr,
            numAttrs: u32::from(shape.pdl),
        };
        cuLaunchKernelEx(&config, self.func.cu_function(), params.as_mut_ptr(), std::ptr::null_mut()).result()?;
        Ok(())
    }
}
