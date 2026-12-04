# insystem images. Weights are not in the image: mount the model directory at /model.
#   docker build --target cuda -t insystem:cuda .     NVIDIA GPUs (sm_90a, sm_100a kernel packages)
#   docker build --target cpu  -t insystem:cpu  .     CPU only
#   docker run --gpus all -p 8000:8000 -v /path/to/model:/model:ro insystem:cuda

ARG CUDA=13.0.1

FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked --bin insystem && cp target/release/insystem /insystem

FROM nvidia/cuda:${CUDA}-devel-ubuntu24.04 AS kernels
WORKDIR /src
COPY tools/build-kernels.sh tools/
COPY kernels kernels
RUN for a in sm_90a sm_100a; do tools/build-kernels.sh $a /kernels/$a; done

FROM ubuntu:24.04 AS cpu
RUN useradd --system --uid 10001 insystem
COPY --from=build /insystem /usr/local/bin/insystem
USER insystem
EXPOSE 8000
ENTRYPOINT ["insystem"]
CMD ["serve", "--addr", "0.0.0.0:8000", "--model", "/model"]

FROM nvidia/cuda:${CUDA}-runtime-ubuntu24.04 AS cuda
RUN useradd --system --uid 10001 insystem
COPY --from=build /insystem /usr/local/bin/insystem
COPY --from=kernels /kernels /opt/insystem/kernels
USER insystem
EXPOSE 8000
ENTRYPOINT ["insystem"]
CMD ["serve", "--addr", "0.0.0.0:8000", "--model", "/model", "--device", "cuda", "--kernels", "/opt/insystem/kernels"]
