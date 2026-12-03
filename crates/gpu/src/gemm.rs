//! Dense matmuls through cuBLAS: bf16 inputs, f32 accumulation and output.

use std::sync::Arc;

use cudarc::cublas::{result, sys, CudaBlas};
use cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut};

pub struct Gemm {
    blas: CudaBlas,
    stream: Arc<CudaStream>,
}

impl Gemm {
    pub fn new(stream: Arc<CudaStream>) -> anyhow::Result<Self> {
        Ok(Self { blas: CudaBlas::new(Arc::clone(&stream))?, stream })
    }

    /// `y[m, n] = x[m, k] · w[n, k]ᵀ`, all row-major; x and w bf16 (as u16), y f32.
    pub fn bf16_f32<X: DevicePtr<u16>, W: DevicePtr<u16>, Y: DevicePtrMut<f32>>(&self, x: &X, w: &W, y: &mut Y, m: usize, n: usize, k: usize) -> anyhow::Result<()> {
        let (xp, _x) = x.device_ptr(&self.stream);
        let (wp, _w) = w.device_ptr(&self.stream);
        let (yp, _y) = y.device_ptr_mut(&self.stream);
        let (alpha, beta) = (1f32, 0f32);
        // Column-major view: yᵀ[n, m] = w[n, k] · xᵀ[k, m], with w stored as its transpose.
        unsafe {
            result::gemm_ex(
                *self.blas.handle(),
                sys::cublasOperation_t::CUBLAS_OP_T,
                sys::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32 as *const _,
                wp as *const _,
                sys::cudaDataType::CUDA_R_16BF,
                k as i32,
                xp as *const _,
                sys::cudaDataType::CUDA_R_16BF,
                k as i32,
                &beta as *const f32 as *const _,
                yp as *mut _,
                sys::cudaDataType::CUDA_R_32F,
                n as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    }
}
