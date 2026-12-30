//! A setup: what an engine chooses at each of its decision points, as plain values or as a
//! script that answers from the facts of the engine.
//!
//! The scheduler asks its policy at four points. A script answers any of them with a function:
//! - `step(f)`, once per step: a map with any of `admit`, `prompt_tokens`, `step_tokens`,
//!   `drafts` and `reserve_tokens`; what it leaves out comes from the setup's values.
//! - `rank(f, r)`, when a request arrives: a whole number; waiting requests are admitted lowest
//!   first, in arrival order among equals.
//! - `victim(f, r)`, for each running request when the cache has no room: a whole number; the
//!   highest is sent back to wait.
//! - `keep(f, r, p)`, when a request finishes, for each part of what it leaves in the cache: a
//!   map with any of `rank` (a whole number; free cached blocks are reused lowest first, the
//!   earliest freed among equals), `save` (copy the part to the block store now) and `discard`
//!   (do not copy it there when its room is taken).
//!
//! `f` holds the fields of [`StepFacts`] as of the last step planned, `r` those of
//! [`RequestFacts`] and `p` those of [`PartFacts`]. Scripts run in a box: no files, no clock, no state between calls, and a
//! bound on the work of one call. The scheduler holds every answer to what the engine can do,
//! so a policy changes how fast requests are served and never what they are answered.
//!
//! A setup may also name a [`Layout`]: sizes an engine takes when it starts. A running engine
//! takes a setup only when its layout is the one the engine started with.

use rhai::{Dynamic, Engine, Map, Scope, AST};
use serde::{Deserialize, Serialize};

use crate::profile::MAX_DRAFTS;

/// Declares a facts struct of whole numbers with each field's description, the text a script's
/// author reads.
macro_rules! facts {
    ($(#[$meta:meta])* $name:ident, $table:ident { $($(#[doc = $doc:literal])+ $field:ident,)+ }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
        pub struct $name {
            $($(#[doc = $doc])+ pub $field: usize,)+
        }

        /// Each field's name and description.
        pub const $table: &[(&str, &str)] = &[$((stringify!($field), concat!($($doc),+)),)+];

        impl $name {
            fn map(&self) -> Map {
                let mut m = Map::new();
                $(m.insert(stringify!($field).into(), Dynamic::from(self.$field as i64));)+
                m
            }
        }
    };
}

facts! {
    /// What the scheduler knows as it plans a step.
    StepFacts, STEP_FACTS {
        /// Sequences that have a token to decode this step.
        decode_rows,
        /// Running sequences still computing their prompt.
        prompts_under_way,
        /// Prompt tokens those sequences have left to compute.
        prompt_tokens_left,
        /// Requests not admitted yet.
        waiting,
        /// Prompt tokens of the waiting requests.
        waiting_tokens,
        /// Prompt tokens of the waiting requests that were in the cache when each arrived.
        waiting_cached_tokens,
        /// Prompt tokens of the shortest and of the longest waiting request.
        waiting_shortest,
        /// (see waiting_shortest)
        waiting_longest,
        /// Steps the first waiting request has waited.
        waited_steps,
        /// Milliseconds the request waiting longest has waited.
        oldest_wait_ms,
        /// Steps since one admitted a request.
        steps_since_admission,
        /// Sequences running.
        running,
        /// Tokens the running sequences hold in the cache.
        running_tokens,
        /// Output tokens the running sequences may still produce.
        output_tokens_left,
        /// Most sequences the engine runs.
        max_seqs,
        /// Most tokens the engine takes in one step.
        max_step_tokens,
        /// Most tokens a sequence may hold.
        max_model_len,
        /// Steps submitted whose results have not returned.
        inflight_steps,
        /// Steps planned so far.
        step,
        /// Milliseconds since the engine started.
        time_ms,
        /// Microseconds the last finished step took.
        last_step_us,
        /// Output tokens per second over recent steps.
        tokens_per_s,
        /// Requests that arrived, and that finished, since the previous step.
        arrived,
        /// (see arrived)
        finished,
        /// Requests arriving per minute over recent steps.
        arrivals_per_min,
        /// Tokens in one KV cache block, and the blocks the cache has.
        block_size,
        /// (see block_size)
        kv_blocks,
        /// Share of the cache's blocks that are free (cached prefixes included), in thousandths.
        free_kv_permille,
        /// Share of the cache's blocks holding a cached prefix, in use or free, in thousandths.
        cached_kv_permille,
        /// Share of recent requests' prompt tokens found in the cache, in thousandths.
        cache_hit_permille,
        /// Share of the block store in use, in thousandths; 0 with no store.
        store_used_permille,
        /// Share of recent draft tokens that were right, in thousandths.
        draft_accept_permille,
        /// Times a running sequence was sent back to wait for lack of cache room, so far.
        preemptions,
        /// Output tokens each admitted request is promised cache room for.
        reserve_tokens,
        /// Cached blocks reused for something else, so far.
        cache_evictions,
    }
}

facts! {
    /// What the scheduler knows of one request.
    RequestFacts, REQUEST_FACTS {
        /// Its prompt tokens.
        prompt_tokens,
        /// Prompt tokens found in the cache: when it arrived while it waits, when it was admitted once it runs.
        cached_tokens,
        /// Most output tokens it asked for.
        max_tokens,
        /// Output tokens it has so far.
        output_tokens,
        /// Tokens it holds in the cache.
        kv_tokens,
        /// Steps and milliseconds since it arrived.
        age_steps,
        /// (see age_steps)
        age_ms,
        /// Times it was sent back to wait.
        preemptions,
        /// 1 when sampled greedily with no grammar (it may take drafts), else 0.
        greedy,
        /// 1 when a grammar constrains its output, else 0.
        constrained,
    }
}

facts! {
    /// What the scheduler knows of one part of what a finished request leaves in the cache: a
    /// run of its blocks alike in `hits`, `holders` and `in_store`.
    PartFacts, PART_FACTS {
        /// Tokens of the request before this part.
        start_tokens,
        /// Tokens in this part.
        tokens,
        /// Times a later request's prompt found this part in the cache.
        hits,
        /// Other running requests holding this part; it is free once none does.
        holders,
        /// Milliseconds since this part's first block was computed.
        age_ms,
        /// 1 when the block store holds this part, else 0.
        in_store,
    }
}

facts! {
    /// What `cache` is told of one free cached block, beside its rank.
    BlockFacts, BLOCK_FACTS {
        /// Its number in the list, which names it in the answer.
        id,
        /// Tokens of its prefix before it.
        start_tokens,
        /// Tokens it holds.
        tokens,
        /// Times a later request's prompt found it in the cache.
        hits,
        /// Milliseconds since it was computed.
        age_ms,
        /// 1 when the block store holds it, else 0.
        in_store,
        /// 1 when it is not saved to the block store when its room is taken.
        discard,
    }
}

facts! {
    /// What a plan is told of one request beside its request facts.
    RowFacts, ROW_FACTS {
        /// Its number, which names it in the answer.
        id,
        /// Tokens it has that are not computed yet: more than one while its prompt is under way.
        tokens_left,
        /// 1 when a running request can be given work in this step, 0 while it waits for a step in flight or has no more to do.
        ready,
        /// 1 for a waiting request that no other is admitted ahead of.
        front,
    }
}

/// A policy's answer for one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepChoice {
    /// Most waiting requests admitted this step.
    pub admit: usize,
    /// Most prompt tokens the step computes; decode rows do not count against it.
    pub prompt_tokens: usize,
    /// Most draft tokens per greedy decode row.
    pub drafts: usize,
    /// Most tokens the step holds: decode rows, their drafts and prompt tokens together.
    pub step_tokens: usize,
    /// Output tokens an admitted request is promised cache room for; none for the engine's own.
    pub reserve_tokens: Option<usize>,
}

/// One request in a plan: the most tokens and drafts it is given in the step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanRow {
    pub id: u64,
    pub tokens: usize,
    pub drafts: usize,
}

/// A script's whole answer for one step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// Running requests sent back to wait before anything else.
    pub preempt: Vec<u64>,
    /// Running requests given work, in the order they take the step's tokens and cache room.
    pub run: Vec<PlanRow>,
    /// Waiting requests admitted, in order.
    pub admit: Vec<PlanRow>,
    pub reserve_tokens: Option<usize>,
}

/// A policy's answer for one part of what a finished request leaves in the cache.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Keep {
    /// Free cached blocks are reused lowest rank first.
    pub rank: i64,
    /// The part is copied to the block store now.
    pub save: bool,
    /// The part is not copied to the block store when its room is taken.
    pub discard: bool,
}

/// The values a setup answers with where it has no script, or its script says nothing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Values {
    /// While sequences run, waiting requests are admitted on every this-many-th step.
    #[serde(default = "one")]
    pub admit_every: usize,
    /// Most prompt tokens one step computes; none for all the step holds.
    #[serde(default)]
    pub prompt_tokens: Option<usize>,
    /// Most draft tokens per greedy decode row.
    #[serde(default)]
    pub drafts: usize,
    /// Most tokens one step holds; none for the most the engine takes.
    #[serde(default)]
    pub step_tokens: Option<usize>,
    /// Output tokens an admitted request is promised cache room for; none for the engine's own.
    #[serde(default)]
    pub reserve_tokens: Option<usize>,
}

fn one() -> usize {
    1
}

impl Default for Values {
    fn default() -> Self {
        Self { admit_every: 1, prompt_tokens: None, drafts: 0, step_tokens: None, reserve_tokens: None }
    }
}

impl Values {
    fn choose(&self, f: &StepFacts) -> StepChoice {
        let due = f.running == 0 || f.steps_since_admission + 1 >= self.admit_every;
        StepChoice {
            admit: if due { usize::MAX } else { 0 },
            prompt_tokens: self.prompt_tokens.unwrap_or(usize::MAX),
            drafts: self.drafts,
            step_tokens: self.step_tokens.unwrap_or(usize::MAX),
            reserve_tokens: self.reserve_tokens,
        }
    }
}

/// Sizes of an engine; a field left out is the one the engine started with. A running engine
/// takes step sizes up to its own; the memory sizes and the decode sizes are taken only at start.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    /// Most sequences the engine runs.
    #[serde(default)]
    pub max_num_seqs: Option<usize>,
    /// Most tokens the engine takes in one step.
    #[serde(default)]
    pub max_num_batched_tokens: Option<usize>,
    /// Steps the engine keeps in flight.
    #[serde(default)]
    pub pipeline_depth: Option<usize>,
    /// Tokens the KV cache holds.
    #[serde(default)]
    pub kv_tokens: Option<usize>,
    /// Tokens the block store holds.
    #[serde(default)]
    pub store_tokens: Option<usize>,
    /// Batch sizes a decode step is padded up to, ascending; empty pads none.
    #[serde(default)]
    pub decode_sizes: Option<Vec<usize>>,
}

impl Layout {
    /// Whether an engine started with `engine` takes this layout while it runs: no step size
    /// above the one it started with, and the memory sizes it started with.
    pub fn fits(&self, engine: &Layout) -> bool {
        let same = |want: Option<usize>, has: Option<usize>| want.is_none() || want == has;
        let within = |want: Option<usize>, has: Option<usize>| want.is_none() || want <= has;
        within(self.max_num_seqs, engine.max_num_seqs)
            && within(self.max_num_batched_tokens, engine.max_num_batched_tokens)
            && within(self.pipeline_depth, engine.pipeline_depth)
            && same(self.kv_tokens, engine.kv_tokens)
            && same(self.store_tokens, engine.store_tokens)
            && (self.decode_sizes.is_none() || self.decode_sizes == engine.decode_sizes)
    }

    /// Whether an engine like `engine` could be started with this layout: every size in its
    /// range, and the cache and the store together within what `engine`'s take.
    pub fn check(&self, engine: &Layout) -> Result<(), String> {
        let within = |name: &str, v: Option<usize>, lo: usize, hi: usize| match v {
            Some(v) if v < lo || v > hi => Err(format!("layout: {name} is {v}, not {lo} to {hi}")),
            _ => Ok(()),
        };
        within("max_num_seqs", self.max_num_seqs, 1, MAX_LAYOUT_SEQS)?;
        within("max_num_batched_tokens", self.max_num_batched_tokens, 16, MAX_LAYOUT_STEP_TOKENS)?;
        within("pipeline_depth", self.pipeline_depth, 1, MAX_LAYOUT_DEPTH)?;
        let (kv, store) = (engine.kv_tokens.unwrap_or(0), engine.store_tokens.unwrap_or(0));
        within("kv_tokens", self.kv_tokens, 1, usize::MAX)?;
        if let Some(sizes) = &self.decode_sizes {
            let ascending = sizes.windows(2).all(|w| w[0] < w[1]);
            if sizes.len() > MAX_LAYOUT_DECODE_SIZES || !ascending || sizes.iter().any(|b| !(1..=MAX_LAYOUT_SEQS).contains(b)) {
                return Err(format!("layout: decode_sizes is at most {MAX_LAYOUT_DECODE_SIZES} ascending sizes of 1 to {MAX_LAYOUT_SEQS}"));
            }
        }
        let asked = self.kv_tokens.unwrap_or(kv).saturating_add(self.store_tokens.unwrap_or(store));
        if asked > kv + store {
            return Err(format!("layout: kv_tokens and store_tokens come to {asked}, more than the {} the engine's memory holds", kv + store));
        }
        Ok(())
    }

    /// This layout, with `engine`'s sizes where it names none.
    pub fn over(&self, engine: &Layout) -> Layout {
        Layout {
            max_num_seqs: self.max_num_seqs.or(engine.max_num_seqs),
            max_num_batched_tokens: self.max_num_batched_tokens.or(engine.max_num_batched_tokens),
            pipeline_depth: self.pipeline_depth.or(engine.pipeline_depth),
            kv_tokens: self.kv_tokens.or(engine.kv_tokens),
            store_tokens: self.store_tokens.or(engine.store_tokens),
            decode_sizes: self.decode_sizes.clone().or_else(|| engine.decode_sizes.clone()),
        }
    }
}

/// A setup as it is stored and sent: its values, the source of its script if it has one, and
/// the layout it needs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Setup {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub values: Values,
    #[serde(default)]
    pub script: Option<String>,
    #[serde(default)]
    pub layout: Layout,
}

/// Work one call of a script may do, in the script engine's operations.
const MAX_OPERATIONS: u64 = 20_000;
/// More operations a `plan` call may take for each request it is told of.
pub const ROW_OPERATIONS: u64 = 400;
/// Most waiting requests a plan is told of: the first in the order they wait.
pub const MAX_PLAN_WAITING: usize = 1024;
/// Most free cached blocks `cache` is told of: those whose room is taken first.
pub const MAX_CACHE_BLOCKS: usize = 256;
/// Times a plan may send one request back to wait.
pub const MAX_PLAN_PREEMPTIONS: usize = 8;
/// Passes a plan may leave a running request out of before the engine runs it first.
pub const MAX_LEFT_OUT: u64 = 64;
/// Calls in a row a script may fail before the policy answers from its values alone.
const MAX_FAILURES: u32 = 8;
/// Steps a request waits, with room to run it, before it is admitted whatever the policy says.
pub const MAX_WAITED_STEPS: usize = 256;
/// The most a layout may name for sequences, a step's tokens and steps in flight.
pub const MAX_LAYOUT_SEQS: usize = 4096;
pub const MAX_LAYOUT_DECODE_SIZES: usize = 64;
pub const MAX_LAYOUT_STEP_TOKENS: usize = 65536;
pub const MAX_LAYOUT_DEPTH: usize = 4;
/// Most parts of one finished request a policy is asked about.
pub const MAX_PARTS: usize = 8;
/// Prompts under way are given at least this share of a step's tokens: one in this many.
pub const MIN_PROMPT_SHARE: usize = 16;
/// The functions a script may define, with the number of arguments each takes.
const FUNCTIONS: [(&str, usize); 6] = [("step", 1), ("rank", 2), ("victim", 2), ("keep", 3), ("plan", 3), ("cache", 2)];

struct Script {
    engine: Engine,
    ast: AST,
    /// Which of `FUNCTIONS` the script defines.
    has: [bool; 6],
}

/// A setup ready to answer: its script compiled.
pub struct Policy {
    setup: Setup,
    script: Option<Script>,
    failures: u32,
    /// Most draft tokens per row this engine takes from any answer.
    pub max_drafts: usize,
    /// Calls the script failed, and the last failure.
    pub errors: u64,
    pub last_error: Option<String>,
}

impl Default for Policy {
    fn default() -> Self {
        Self::values(Values::default())
    }
}

impl Policy {
    pub fn values(values: Values) -> Self {
        Self { setup: Setup { values, ..Default::default() }, script: None, failures: 0, max_drafts: MAX_DRAFTS, errors: 0, last_error: None }
    }

    /// Compiles `setup`'s script; fails when it does not compile, defines none of the functions
    /// a script answers with or one of them with other arguments, or fails on the facts of an
    /// idle engine.
    pub fn new(setup: Setup) -> Result<Self, String> {
        let script = match &setup.script {
            None => None,
            Some(src) => {
                let mut engine = Engine::new_raw();
                engine.register_global_module(rhai::packages::Package::as_shared_module(&rhai::packages::CorePackage::new()));
                engine.register_global_module(rhai::packages::Package::as_shared_module(&rhai::packages::BasicArrayPackage::new()));
                engine.register_global_module(rhai::packages::Package::as_shared_module(&rhai::packages::BasicMapPackage::new()));
                engine.set_max_operations(MAX_OPERATIONS);
                engine.set_max_call_levels(16);
                engine.set_max_expr_depths(64, 32);
                engine.set_max_string_size(1024);
                engine.set_max_array_size(MAX_LAYOUT_SEQS + MAX_PLAN_WAITING);
                engine.set_max_map_size((MAX_LAYOUT_SEQS + MAX_PLAN_WAITING) * 64);
                let ast = engine.compile(src).map_err(|e| format!("script: {e}"))?;
                let has = FUNCTIONS.map(|(name, args)| ast.iter_functions().any(|f| f.name == name && f.params.len() == args));
                if !has.contains(&true) {
                    return Err("script: none of step(f), rank(f, r), victim(f, r), keep(f, r, p), plan(f, running, waiting), cache(f, blocks)".into());
                }
                if let Some((name, args)) = FUNCTIONS.iter().find(|(name, args)| ast.iter_functions().any(|f| f.name == *name && f.params.len() != *args)) {
                    return Err(format!("script: {name} takes {args} arguments"));
                }
                Some(Script { engine, ast, has })
            }
        };
        let mut p = Self { setup, script, failures: 0, max_drafts: MAX_DRAFTS, errors: 0, last_error: None };
        let (f, r) = (StepFacts { max_seqs: 1, max_step_tokens: 1, free_kv_permille: 1000, ..Default::default() }, RequestFacts { prompt_tokens: 1, max_tokens: 1, ..Default::default() });
        p.choose(&f);
        p.rank(&f, &r);
        p.victim(&f, &r);
        p.keep(&f, &r, &PartFacts { tokens: 1, ..Default::default() });
        p.cache(&f, &[(BlockFacts { tokens: 1, ..Default::default() }, 0)]);
        p.plan(&f, vec![(r, RowFacts { id: 1, ready: 1, ..Default::default() })], vec![(r, RowFacts { id: 2, tokens_left: 1, ..Default::default() })]);
        p.failures = 0;
        match p.last_error.take() {
            Some(e) => Err(format!("script: {e}")),
            None => Ok(p),
        }
    }

    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    /// Whether the script orders waiting requests.
    pub fn ranks(&self) -> bool {
        self.defines(1)
    }

    fn defines(&self, function: usize) -> bool {
        self.failures < MAX_FAILURES && self.script.as_ref().is_some_and(|s| s.has[function])
    }

    /// Calls the script's `function` if it defines it; a failure is counted and answers nothing.
    fn call<T: Clone + Send + Sync + 'static>(&mut self, function: usize, args: impl rhai::FuncArgs) -> Option<T> {
        if !self.defines(function) {
            return None;
        }
        let s = self.script.as_ref()?;
        match s.engine.call_fn::<T>(&mut Scope::new(), &s.ast, FUNCTIONS[function].0, args) {
            Ok(v) => {
                self.failures = 0;
                Some(v)
            }
            Err(e) => {
                self.fail(e.to_string());
                None
            }
        }
    }

    fn fail(&mut self, error: String) {
        self.failures += 1;
        self.errors += 1;
        self.last_error = Some(error);
    }

    /// The whole number `map` holds at `key`, if any; a value of another kind is a failure.
    fn number(&mut self, map: &Map, key: &str) -> Option<usize> {
        match map.get(key)?.as_int() {
            Ok(n) => Some(n.max(0) as usize),
            Err(kind) => {
                self.fail(format!("{key} is {kind}, not a whole number"));
                None
            }
        }
    }

    /// The choice for a step with facts `f`, held to what the engine allows. With nothing
    /// running, or once a request has waited `MAX_WAITED_STEPS` or no request was admitted for
    /// that long, at least one is admitted and its prompt gets a `MIN_PROMPT_SHARE`th of a step's
    /// tokens beyond what prompts under way have left. Prompts under way always get that share.
    /// A step holds at most the engine's tokens and at least its decode rows and that share.
    pub fn choose(&mut self, f: &StepFacts) -> StepChoice {
        let mut c = self.setup.values.choose(f);
        if let Some(said) = self.call::<Map>(0, (f.map(),)) {
            c.admit = self.number(&said, "admit").unwrap_or(c.admit);
            c.prompt_tokens = self.number(&said, "prompt_tokens").unwrap_or(c.prompt_tokens);
            c.drafts = self.number(&said, "drafts").unwrap_or(c.drafts);
            c.step_tokens = self.number(&said, "step_tokens").unwrap_or(c.step_tokens);
            c.reserve_tokens = self.number(&said, "reserve_tokens").or(c.reserve_tokens);
        }
        c.drafts = c.drafts.min(self.max_drafts);
        let share = (f.max_step_tokens / MIN_PROMPT_SHARE).max(1);
        c.step_tokens = c.step_tokens.clamp((f.decode_rows + share).min(f.max_step_tokens), f.max_step_tokens.max(1));
        let overdue = f.waiting > 0 && (f.waited_steps >= MAX_WAITED_STEPS || f.steps_since_admission >= MAX_WAITED_STEPS);
        if f.running == 0 || overdue {
            c.admit = c.admit.max(1);
            c.prompt_tokens = c.prompt_tokens.max(f.prompt_tokens_left.saturating_add(share));
        } else if f.prompts_under_way > 0 {
            c.prompt_tokens = c.prompt_tokens.max(share);
        }
        c
    }

    /// Where an arriving request stands among the waiting: lowest first. Zero with no `rank`.
    pub fn rank(&mut self, f: &StepFacts, r: &RequestFacts) -> i64 {
        self.call::<i64>(1, (f.map(), r.map())).unwrap_or(0)
    }

    /// How readily a running request is sent back to wait: the highest goes. None with no
    /// `victim`.
    pub fn victim(&mut self, f: &StepFacts, r: &RequestFacts) -> Option<i64> {
        self.call::<i64>(2, (f.map(), r.map()))
    }

    /// What becomes of one part of what a finished request leaves in the cache. With no
    /// `keep`, it is freed at rank 0 and saved only when its room is taken.
    pub fn keep(&mut self, f: &StepFacts, r: &RequestFacts, p: &PartFacts) -> Keep {
        let mut k = Keep::default();
        if let Some(said) = self.call::<Map>(3, (f.map(), r.map(), p.map())) {
            match said.get("rank").map(Dynamic::as_int) {
                Some(Ok(n)) => k.rank = n,
                Some(Err(kind)) => self.fail(format!("rank is {kind}, not a whole number")),
                None => {}
            }
            k.save = self.number(&said, "save").is_some_and(|n| n > 0);
            k.discard = self.number(&said, "discard").is_some_and(|n| n > 0);
        }
        k
    }

    /// Whether the script plans each step whole.
    pub fn plans(&self) -> bool {
        self.defines(4)
    }

    /// The script's plan for a step from every running request and the waiting ones. None when
    /// it has no `plan` or the call fails.
    pub fn plan(&mut self, f: &StepFacts, running: Vec<(RequestFacts, RowFacts)>, waiting: Vec<(RequestFacts, RowFacts)>) -> Option<Plan> {
        if !self.plans() {
            return None;
        }
        let rows = |rows: Vec<(RequestFacts, RowFacts)>| -> rhai::Array {
            rows.iter()
                .map(|(r, row)| {
                    let mut m = r.map();
                    m.extend(row.map());
                    Dynamic::from_map(m)
                })
                .collect()
        };
        let most = MAX_OPERATIONS + ROW_OPERATIONS * (running.len() + waiting.len()) as u64;
        self.script.as_mut()?.engine.set_max_operations(most);
        let said = self.call::<Map>(4, (f.map(), rows(running), rows(waiting)));
        self.script.as_mut()?.engine.set_max_operations(MAX_OPERATIONS);
        let said = said?;
        let mut plan = Plan { reserve_tokens: self.number(&said, "reserve_tokens"), ..Default::default() };
        for (key, into) in [("run", &mut plan.run), ("admit", &mut plan.admit)] {
            let Some(list) = said.get(key) else { continue };
            let Some(list) = list.read_lock::<rhai::Array>() else {
                self.fail(format!("{key} is not an array"));
                return None;
            };
            for row in list.iter() {
                let Some(row) = row.read_lock::<Map>() else {
                    self.fail(format!("{key} holds what is not a map"));
                    return None;
                };
                let Some(id) = self.number(&row, "id") else {
                    self.fail(format!("a map in {key} has no id"));
                    return None;
                };
                let tokens = if row.contains_key("tokens") { self.number(&row, "tokens")? } else { usize::MAX };
                into.push(PlanRow { id: id as u64, tokens, drafts: self.number(&row, "drafts").unwrap_or(0).min(self.max_drafts) });
            }
        }
        if let Some(list) = said.get("preempt") {
            let Some(list) = list.read_lock::<rhai::Array>() else {
                self.fail("preempt is not an array".into());
                return None;
            };
            for id in list.iter() {
                match id.as_int() {
                    Ok(id) => plan.preempt.push(id.max(0) as u64),
                    Err(kind) => {
                        self.fail(format!("preempt holds {kind}, not a whole number"));
                        return None;
                    }
                }
            }
        }
        Some(plan)
    }

    /// Whether the script ranks the free cached blocks again.
    pub fn caches(&self) -> bool {
        self.defines(5)
    }

    /// The script's new rank and `discard` for any of `blocks`, each given with its rank; a
    /// key it leaves out stays as it is.
    pub fn cache(&mut self, f: &StepFacts, blocks: &[(BlockFacts, i64)]) -> Vec<(usize, i64, bool)> {
        if !self.caches() {
            return Vec::new();
        }
        let told: rhai::Array = blocks
            .iter()
            .map(|(b, rank)| {
                let mut m = b.map();
                m.insert("rank".into(), Dynamic::from_int(*rank));
                Dynamic::from_map(m)
            })
            .collect();
        let most = MAX_OPERATIONS + ROW_OPERATIONS * blocks.len() as u64;
        if let Some(s) = self.script.as_mut() {
            s.engine.set_max_operations(most);
        }
        let said = self.call::<rhai::Array>(5, (f.map(), told));
        if let Some(s) = self.script.as_mut() {
            s.engine.set_max_operations(MAX_OPERATIONS);
        }
        let mut out = Vec::new();
        for entry in said.unwrap_or_default() {
            let Some(entry) = entry.read_lock::<Map>() else {
                self.fail("cache returned what is not a map".into());
                return Vec::new();
            };
            let Some(&(b, rank)) = self.number(&entry, "id").and_then(|id| blocks.get(id)) else { continue };
            let rank = match entry.get("rank").map(Dynamic::as_int) {
                Some(Ok(n)) => n,
                Some(Err(kind)) => {
                    self.fail(format!("rank is {kind}, not a whole number"));
                    return Vec::new();
                }
                None => rank,
            };
            let discard = if entry.contains_key("discard") { self.number(&entry, "discard").is_some_and(|n| n > 0) } else { b.discard > 0 };
            out.push((b.id, rank, discard));
        }
        out
    }

    /// Whether the script says what is kept.
    pub fn keeps(&self) -> bool {
        self.defines(3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> StepFacts {
        StepFacts { decode_rows: 100, waiting: 3, waiting_tokens: 90, running: 100, max_seqs: 512, max_step_tokens: 2048, free_kv_permille: 900, ..Default::default() }
    }

    #[test]
    fn values_admit_on_every_nth_step_and_when_idle() {
        let mut p = Policy::values(Values { admit_every: 4, prompt_tokens: Some(256), drafts: 2, step_tokens: None, reserve_tokens: None });
        assert_eq!(p.choose(&facts()), StepChoice { admit: 0, prompt_tokens: 256, drafts: 2, step_tokens: 2048, reserve_tokens: None });
        assert_eq!(p.choose(&StepFacts { steps_since_admission: 3, ..facts() }).admit, usize::MAX);
        assert_eq!(p.choose(&StepFacts { running: 0, decode_rows: 0, ..facts() }).admit, usize::MAX);
    }

    #[test]
    fn a_step_holds_what_the_setup_says_within_the_engines_bounds() {
        let mut p = Policy::values(Values { step_tokens: Some(1024), ..Default::default() });
        assert_eq!(p.choose(&facts()).step_tokens, 1024);
        // Never fewer than the decode rows and a prompt's share, never more than the engine takes.
        let mut p = Policy::new(Setup { script: Some("fn step(f) { #{step_tokens: 50} }".into()), ..Default::default() }).unwrap();
        assert_eq!(p.choose(&facts()).step_tokens, 100 + 128);
        let mut p = Policy::values(Values { step_tokens: Some(1 << 20), ..Default::default() });
        assert_eq!(p.choose(&facts()).step_tokens, 2048);
    }

    #[test]
    fn a_script_answers_from_the_facts_and_values_fill_what_it_leaves_out() {
        let script = "fn step(f) { if f.decode_rows >= 64 && f.steps_since_admission < 3 { #{admit: 0} } else { #{admit: f.waiting, prompt_tokens: 512} } }";
        let mut p = Policy::new(Setup { name: "gather".into(), values: Values { drafts: 1, ..Default::default() }, script: Some(script.into()), ..Default::default() }).unwrap();
        assert_eq!(p.choose(&facts()), StepChoice { admit: 0, prompt_tokens: usize::MAX, drafts: 1, step_tokens: 2048, reserve_tokens: None });
        assert_eq!(p.choose(&StepFacts { steps_since_admission: 3, ..facts() }), StepChoice { admit: 3, prompt_tokens: 512, drafts: 1, step_tokens: 2048, reserve_tokens: None });
        assert_eq!(p.errors, 0);
    }

    #[test]
    fn a_waiting_request_is_admitted_whatever_the_policy_says() {
        let mut p = Policy::new(Setup { script: Some("fn step(f) { #{admit: 0, prompt_tokens: 0, drafts: 99} }".into()), ..Default::default() }).unwrap();
        assert_eq!(p.choose(&facts()), StepChoice { admit: 0, prompt_tokens: 0, drafts: MAX_DRAFTS, step_tokens: 2048, reserve_tokens: None });
        let starved = p.choose(&StepFacts { waited_steps: MAX_WAITED_STEPS, ..facts() });
        assert_eq!((starved.admit, starved.prompt_tokens), (1, 128));
        let unadmitted = p.choose(&StepFacts { steps_since_admission: MAX_WAITED_STEPS, ..facts() });
        assert_eq!((unadmitted.admit, unadmitted.prompt_tokens), (1, 128));
        let idle = p.choose(&StepFacts { running: 0, decode_rows: 0, ..facts() });
        assert_eq!((idle.admit, idle.prompt_tokens), (1, 128));
        // A prompt under way keeps a share of each step.
        assert_eq!(p.choose(&StepFacts { prompts_under_way: 1, ..facts() }).prompt_tokens, 2048 / MIN_PROMPT_SHARE);
    }

    #[test]
    fn a_script_orders_the_waiting_picks_who_waits_again_and_says_what_is_kept() {
        let script = "fn rank(f, r) { r.prompt_tokens - r.cached_tokens } fn victim(f, r) { r.kv_tokens } fn keep(f, r, p) { #{rank: p.hits * 100 - p.start_tokens, save: 1 - p.in_store} }";
        let mut p = Policy::new(Setup { script: Some(script.into()), ..Default::default() }).unwrap();
        let r = RequestFacts { prompt_tokens: 900, cached_tokens: 640, kv_tokens: 1200, ..Default::default() };
        assert!(p.ranks());
        assert_eq!(p.rank(&facts(), &r), 260);
        assert_eq!(p.victim(&facts(), &r), Some(1200));
        let part = PartFacts { start_tokens: 640, tokens: 256, hits: 3, ..Default::default() };
        assert_eq!(p.keep(&facts(), &r, &part), Keep { rank: -340, save: true, discard: false });
        // The step is still answered by the values.
        assert_eq!(p.choose(&facts()).admit, usize::MAX);
        // A setup with no script orders by arrival, sends the newest back and keeps everything.
        let mut p = Policy::default();
        assert!(!p.ranks());
        assert_eq!((p.rank(&facts(), &r), p.victim(&facts(), &r), p.keep(&facts(), &r, &part)), (0, None, Keep::default()));
        assert!(Policy::new(Setup { script: Some("fn keep(f, r) { #{} }".into()), ..Default::default() }).is_err());
        assert!(Policy::new(Setup { script: Some("fn rank(f, r) { \"first\" }".into()), ..Default::default() }).is_err());
    }

    #[test]
    fn every_fact_is_described() {
        assert!(STEP_FACTS.iter().chain(REQUEST_FACTS).chain(PART_FACTS).chain(ROW_FACTS).chain(BLOCK_FACTS).all(|(name, text)| !name.is_empty() && text.trim().len() > 8));
        assert_eq!(StepFacts::default().map().len(), STEP_FACTS.len());
    }

    #[test]
    fn a_bad_script_is_refused_and_a_failing_one_falls_back_to_the_values() {
        assert!(Policy::new(Setup { script: Some("fn step(f) {".into()), ..Default::default() }).is_err());
        assert!(Policy::new(Setup { script: Some("fn other(f) { 1 }".into()), ..Default::default() }).is_err());
        assert!(Policy::new(Setup { script: Some("fn step(f) { loop { } }".into()), ..Default::default() }).is_err());
        assert!(Policy::new(Setup { script: Some("fn step(f) { #{admit: \"all\"} }".into()), ..Default::default() }).is_err());
        // Fails only once sequences run: every failing call answers from the values.
        let script = "fn step(f) { if f.running > 0 { throw \"no\" } else { #{} } }";
        let mut p = Policy::new(Setup { values: Values { drafts: 3, ..Default::default() }, script: Some(script.into()), ..Default::default() }).unwrap();
        for _ in 0..20 {
            assert_eq!(p.choose(&facts()).drafts, 3);
        }
        assert_eq!(p.errors, MAX_FAILURES as u64);
        assert!(p.last_error.is_some());
    }

    #[test]
    fn a_setup_reads_from_its_stored_form() {
        let s: Setup = serde_json::from_str(r#"{"name": "a", "values": {"admit_every": 4}}"#).unwrap();
        assert_eq!(s.values, Values { admit_every: 4, ..Default::default() });
        assert!(serde_json::from_str::<Setup>(r#"{"valuez": {}}"#).is_err());
    }

    #[test]
    fn a_layout_fits_an_engine_that_has_every_size_it_names() {
        let engine = Layout { max_num_seqs: Some(64), max_num_batched_tokens: Some(2048), pipeline_depth: Some(2), kv_tokens: Some(1 << 20), store_tokens: Some(0), decode_sizes: Some(vec![1, 16, 64]) };
        assert!(Layout::default().fits(&engine));
        assert!(Layout { max_num_seqs: Some(64), ..Default::default() }.fits(&engine));
        assert!(Layout { max_num_seqs: Some(8), max_num_batched_tokens: Some(512), pipeline_depth: Some(1), ..Default::default() }.fits(&engine));
        assert!(!Layout { max_num_seqs: Some(65), ..Default::default() }.fits(&engine) && !Layout { kv_tokens: Some(1 << 19), ..Default::default() }.fits(&engine));
        let bigger = Layout { store_tokens: Some(1 << 18), ..Default::default() };
        assert!(!bigger.fits(&engine));
        assert_eq!(bigger.over(&engine), Layout { store_tokens: Some(1 << 18), ..engine.clone() });
        assert!(Layout { kv_tokens: Some(1 << 19), store_tokens: Some(1 << 19), max_num_seqs: Some(512), ..Default::default() }.check(&engine).is_ok());
        assert!(bigger.check(&engine).is_err() && Layout { max_num_seqs: Some(0), ..Default::default() }.check(&engine).is_err());
        let sizes = |v: &[usize]| Layout { decode_sizes: Some(v.to_vec()), ..Default::default() };
        assert!(sizes(&[1, 16, 64]).fits(&engine) && !sizes(&[1, 8, 64]).fits(&engine));
        assert!(sizes(&[1, 8, 64]).check(&engine).is_ok() && sizes(&[]).check(&engine).is_ok() && sizes(&[8, 8]).check(&engine).is_err() && sizes(&[0]).check(&engine).is_err());
        let setup: Setup = serde_json::from_str(r#"{"name": "s", "layout": {"kv_tokens": 4096}}"#).unwrap();
        assert_eq!(setup.layout.kv_tokens, Some(4096));
        assert!(serde_json::from_str::<Setup>(r#"{"layout": {"block_size": 32}}"#).is_err());
    }
}
