//! Page-locked host buffers for copies that run asynchronously on a stream.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{result, CudaContext, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, PinnedHostSlice, ValidAsZeroBits};

/// Page-locked host memory. Copies to and from it are queued on a stream and return at once;
/// the caller makes sure none is in flight while the host reads or writes the buffer.
pub struct HostBuf<T> {
    _buf: PinnedHostSlice<T>,
    ptr: *mut T,
    len: usize,
}

// The pointer is owned by `_buf`, which frees it on drop.
unsafe impl<T: Send> Send for HostBuf<T> {}

impl<T: DeviceRepr + ValidAsZeroBits + Copy> HostBuf<T> {
    pub fn new(ctx: &Arc<CudaContext>, len: usize) -> anyhow::Result<Self> {
        let mut buf = unsafe { ctx.alloc_pinned_with_flags::<T>(len.max(1), 0) }?;
        let ptr = buf.as_mut_ptr()?;
        Ok(Self { _buf: buf, ptr, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn host(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn view(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Queues a copy of `self[range]` to the start of `dst`.
    pub fn to_device<D: DevicePtrMut<T>>(&self, stream: &CudaStream, range: Range<usize>, dst: &mut D) -> anyhow::Result<()> {
        anyhow::ensure!(range.end <= self.len && range.len() <= dst.len(), "copy of {range:?} into {} elements", dst.len());
        if range.is_empty() {
            return Ok(());
        }
        let (p, _g) = dst.device_ptr_mut(stream);
        unsafe { result::memcpy_htod_async(p, &self.view()[range], stream.cu_stream()) }?;
        Ok(())
    }

    /// Queues a copy of all of `src` to `self[at..]`.
    pub fn from_device<S: DevicePtr<T>>(&mut self, stream: &CudaStream, src: &S, at: usize) -> anyhow::Result<()> {
        let n = src.len();
        anyhow::ensure!(at + n <= self.len, "copy of {n} elements to {at} of {}", self.len);
        if n == 0 {
            return Ok(());
        }
        let (p, _g) = src.device_ptr(stream);
        let dst = unsafe { std::slice::from_raw_parts_mut(self.ptr.add(at), n) };
        unsafe { result::memcpy_dtoh_async(dst, p, stream.cu_stream()) }?;
        Ok(())
    }
}
