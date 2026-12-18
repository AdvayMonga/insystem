use serde::{Deserialize, Serialize};

pub type RequestId = u64;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SamplingParams {
    /// 0 means greedy.
    pub temperature: f32,
    /// 0 means no top-k cut.
    pub top_k: u32,
    /// 1.0 means no nucleus cut.
    pub top_p: f32,
    /// Seed for this request's random stream; `None` uses the request id.
    pub seed: Option<u64>,
    pub max_tokens: u32,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// Most likely tokens to report with each output token, with their log-probabilities.
    pub top_logprobs: u32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0, seed: None, max_tokens: 16, stop_token_ids: vec![], ignore_eos: false, top_logprobs: 0 }
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub id: RequestId,
    pub prompt: Vec<u32>,
    pub params: SamplingParams,
    /// Prefix-cache namespace: requests share cached blocks only with requests of the same salt.
    pub cache_salt: Option<String>,
    /// A grammar the output must follow.
    pub constraint: Option<Constraint>,
    /// Higher is admitted first and preempted last.
    pub priority: i32,
    /// Expected output tokens, reserved at admission in place of the decode reserve.
    pub osl: Option<u32>,
}

/// A grammar over a request's output tokens, such as a JSON schema, kept by whatever engine
/// checks it.
pub trait Grammar: Send {
    /// The tokens the next sample may take, as a bitset over the vocabulary (token `t` is bit
    /// `t % 32` of word `t / 32`). A grammar that has failed allows only end-of-sequence tokens.
    fn allowed(&mut self) -> Vec<u32>;
    /// Records a sampled token; true once the output is complete.
    fn accept(&mut self, token: u32) -> bool;
}

/// A request's grammar. The scheduler asks it for each sample's allowed tokens and feeds it
/// each sampled token.
#[derive(Clone)]
pub struct Constraint(pub std::sync::Arc<std::sync::Mutex<dyn Grammar>>);

impl Constraint {
    pub fn new(g: impl Grammar + 'static) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(g)))
    }

    pub fn allowed(&self) -> Vec<u32> {
        self.0.lock().expect("grammar lock").allowed()
    }

    pub fn accept(&self, token: u32) -> bool {
        self.0.lock().expect("grammar lock").accept(token)
    }
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Constraint")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    Stop,
    Length,
    Abort,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Abort => "abort",
        }
    }
}

/// What one engine step produced for one request.
#[derive(Clone, Debug)]
pub struct RequestOutput {
    pub id: RequestId,
    pub new_tokens: Vec<u32>,
    pub logprobs: Vec<f32>,
    /// Per new token, the `top_logprobs` most likely tokens there; empty when none were asked.
    pub top_logprobs: Vec<Vec<(u32, f32)>>,
    pub finished: Option<FinishReason>,
    pub num_prompt_tokens: usize,
    /// Prompt tokens served from the prefix cache at admission.
    pub num_cached_tokens: usize,
}
