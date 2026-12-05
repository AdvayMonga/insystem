//! Device memory shared between processes on one machine through CUDA IPC handles.

use std::sync::Arc;

use cudarc::driver::{result, sys, CudaContext, CudaStream};

use crate::HostBuf;

/// Device memory another process can map with its handle.
pub struct SharedAlloc {
    ctx: Arc<CudaContext>,
    ptr: sys::CUdeviceptr,
    bytes: usize,
}

// The allocation is owned here and freed on drop; the driver API is thread-safe.
unsafe impl Send for SharedAlloc {}
unsafe impl Sync for SharedAlloc {}

impl SharedAlloc {
    pub fn new(ctx: &Arc<CudaContext>, bytes: usize) -> anyhow::Result<Self> {
        ctx.bind_to_thread()?;
        let ptr = unsafe { result::malloc_sync(bytes.max(1)) }?;
        Ok(Self { ctx: ctx.clone(), ptr, bytes })
    }

    pub fn ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The IPC handle, hex.
    pub fn handle(&self) -> anyhow::Result<String> {
        self.ctx.bind_to_thread()?;
        let mut h = std::mem::MaybeUninit::<sys::CUipcMemHandle>::uninit();
        unsafe { sys::cuIpcGetMemHandle(h.as_mut_ptr(), self.ptr) }.result()?;
        let h = unsafe { h.assume_init() };
        Ok(h.reserved.iter().map(|&b| format!("{:02x}", b as u8)).collect())
    }
}

impl Drop for SharedAlloc {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let _ = unsafe { result::free_sync(self.ptr) };
    }
}

/// Another process's [`SharedAlloc`], mapped into this one.
pub struct Mapped {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    ptr: sys::CUdeviceptr,
    bytes: usize,
}

unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    pub fn open(ctx: &Arc<CudaContext>, handle: &str, bytes: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(handle.len() == 128, "IPC handle of {} hex digits", handle.len());
        let mut h = sys::CUipcMemHandle { reserved: [0; 64] };
        for (i, b) in h.reserved.iter_mut().enumerate() {
            *b = u8::from_str_radix(&handle[2 * i..2 * i + 2], 16)? as _;
        }
        ctx.bind_to_thread()?;
        let mut ptr: sys::CUdeviceptr = 0;
        unsafe { sys::cuIpcOpenMemHandle_v2(&mut ptr, h, sys::CUipcMem_flags::CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS as u32) }.result()?;
        Ok(Self { ctx: ctx.clone(), stream: ctx.new_stream()?, ptr, bytes })
    }

    pub fn ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }

    /// For each `(offset, len)`, `len` u16 values from byte `offset`, copied on this mapping's
    /// own stream.
    pub fn read(&self, spans: &[(usize, usize)]) -> anyhow::Result<Vec<Vec<u16>>> {
        let total: usize = spans.iter().map(|s| s.1).sum();
        let mut host = HostBuf::<u16>::new(&self.ctx, total)?;
        let mut at = 0;
        for &(off, len) in spans {
            anyhow::ensure!(off + 2 * len <= self.bytes, "span {off}+{len} past the mapping's {} bytes", self.bytes);
            let dst = &mut host.host()[at..at + len];
            unsafe { result::memcpy_dtoh_async(dst, self.ptr + off as u64, self.stream.cu_stream()) }?;
            at += len;
        }
        self.stream.synchronize()?;
        let v = host.view();
        let mut out = Vec::with_capacity(spans.len());
        let mut at = 0;
        for &(_, len) in spans {
            out.push(v[at..at + len].to_vec());
            at += len;
        }
        Ok(out)
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let _ = unsafe { sys::cuIpcCloseMemHandle(self.ptr) };
    }
}
