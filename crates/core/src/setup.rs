//! A setup: what an engine chooses at each of its decision points, as plain values or as a
//! script that answers from the facts of the step.
//!
//! The scheduler asks its policy once per step. A script is the function `step(f)`, where `f`
//! holds the fields of [`StepFacts`]; it returns a map with any of `admit`, `prompt_tokens`,
//! `step_tokens` and `drafts`, and what it leaves out comes from the setup's values. Scripts run in a box: no
//! files, no clock, no state between calls, and a bound on the work of one call. The scheduler
//! holds every answer to what the engine can do, so a policy changes how fast requests are
//! served and never what they are answered.

use rhai::{Dynamic, Engine, Map, Scope, AST};
use serde::{Deserialize, Serialize};

use crate::profile::MAX_DRAFTS;

/// What the scheduler knows as it plans a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct StepFacts {
    /// Sequences that have a token to decode this step.
    pub decode_rows: usize,
    /// Running sequences still computing their prompt, and the prompt tokens they have left.
    pub prompts_under_way: usize,
    pub prompt_tokens_left: usize,
    /// Requests not admitted yet, their prompt tokens, and the steps the first has waited.
    pub waiting: usize,
    pub waiting_tokens: usize,
    pub waited_steps: usize,
    /// Steps since one admitted a request.
    pub steps_since_admission: usize,
    /// Sequences running, and the most the engine runs.
    pub running: usize,
    pub max_seqs: usize,
    /// Most tokens the engine takes in one step.
    pub max_step_tokens: usize,
    /// Share of the KV cache's blocks that are free, in thousandths.
    pub free_kv_permille: usize,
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
}

fn one() -> usize {
    1
}

impl Default for Values {
    fn default() -> Self {
        Self { admit_every: 1, prompt_tokens: None, drafts: 0, step_tokens: None }
    }
}

impl Values {
    fn choose(&self, f: &StepFacts) -> StepChoice {
        let due = f.running == 0 || f.steps_since_admission + 1 >= self.admit_every;
        StepChoice { admit: if due { usize::MAX } else { 0 }, prompt_tokens: self.prompt_tokens.unwrap_or(usize::MAX), drafts: self.drafts, step_tokens: self.step_tokens.unwrap_or(usize::MAX) }
    }
}

/// A setup as it is stored and sent: its values, and the source of its script if it has one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Setup {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub values: Values,
    #[serde(default)]
    pub script: Option<String>,
}

/// Work one call of a script may do, in the script engine's operations.
const MAX_OPERATIONS: u64 = 20_000;
/// Calls in a row a script may fail before the policy answers from its values alone.
const MAX_FAILURES: u32 = 8;
/// Steps a request waits, with room to run it, before it is admitted whatever the policy says.
pub const MAX_WAITED_STEPS: usize = 256;
/// Prompts under way are given at least this share of a step's tokens: one in this many.
pub const MIN_PROMPT_SHARE: usize = 16;

/// A setup ready to answer: its script compiled.
pub struct Policy {
    setup: Setup,
    script: Option<(Engine, AST)>,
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
        Self { setup: Setup { name: String::new(), values, script: None }, script: None, failures: 0, max_drafts: MAX_DRAFTS, errors: 0, last_error: None }
    }

    /// Compiles `setup`'s script; fails when it does not compile or has no `step` function of
    /// one argument.
    pub fn new(setup: Setup) -> Result<Self, String> {
        let script = match &setup.script {
            None => None,
            Some(src) => {
                let mut engine = Engine::new_raw();
                engine.register_global_module(rhai::packages::Package::as_shared_module(&rhai::packages::CorePackage::new()));
                engine.set_max_operations(MAX_OPERATIONS);
                engine.set_max_call_levels(16);
                engine.set_max_expr_depths(64, 32);
                engine.set_max_string_size(1024);
                engine.set_max_array_size(1024);
                engine.set_max_map_size(64);
                let ast = engine.compile(src).map_err(|e| format!("script: {e}"))?;
                if !ast.iter_functions().any(|f| f.name == "step" && f.params.len() == 1) {
                    return Err("script: no function step(f)".into());
                }
                Some((engine, ast))
            }
        };
        let mut p = Self { setup, script, failures: 0, max_drafts: MAX_DRAFTS, errors: 0, last_error: None };
        // A script that fails on the facts of an idle engine is refused.
        p.choose(&StepFacts { max_seqs: 1, max_step_tokens: 1, free_kv_permille: 1000, ..Default::default() });
        match p.last_error.take() {
            Some(e) => Err(format!("script: {e}")),
            None => Ok(p),
        }
    }

    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    /// The choice for a step with facts `f`, held to what the engine allows. With nothing
    /// running, or once a request has waited `MAX_WAITED_STEPS` or no request was admitted for
    /// that long, at least one is admitted and its prompt gets a `MIN_PROMPT_SHARE`th of a step's
    /// tokens beyond what prompts under way have left. Prompts under way always get that share.
    /// A step holds at most the engine's tokens and at least its decode rows and that share.
    pub fn choose(&mut self, f: &StepFacts) -> StepChoice {
        let mut c = self.setup.values.choose(f);
        if self.failures < MAX_FAILURES {
            if let Some((engine, ast)) = &self.script {
                match call(engine, ast, f) {
                    Ok(said) => {
                        self.failures = 0;
                        c.admit = said.0.unwrap_or(c.admit);
                        c.prompt_tokens = said.1.unwrap_or(c.prompt_tokens);
                        c.drafts = said.2.unwrap_or(c.drafts);
                        c.step_tokens = said.3.unwrap_or(c.step_tokens);
                    }
                    Err(e) => {
                        self.failures += 1;
                        self.errors += 1;
                        self.last_error = Some(e);
                    }
                }
            }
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
}

type Said = (Option<usize>, Option<usize>, Option<usize>, Option<usize>);

fn call(engine: &Engine, ast: &AST, f: &StepFacts) -> Result<Said, String> {
    let mut facts = Map::new();
    let mut put = |k: &str, v: usize| {
        facts.insert(k.into(), Dynamic::from(v as i64));
    };
    put("decode_rows", f.decode_rows);
    put("prompts_under_way", f.prompts_under_way);
    put("prompt_tokens_left", f.prompt_tokens_left);
    put("waiting", f.waiting);
    put("waiting_tokens", f.waiting_tokens);
    put("waited_steps", f.waited_steps);
    put("steps_since_admission", f.steps_since_admission);
    put("running", f.running);
    put("max_seqs", f.max_seqs);
    put("max_step_tokens", f.max_step_tokens);
    put("free_kv_permille", f.free_kv_permille);
    let out: Map = engine.call_fn(&mut Scope::new(), ast, "step", (facts,)).map_err(|e| e.to_string())?;
    let get = |k: &str| -> Result<Option<usize>, String> {
        match out.get(k) {
            None => Ok(None),
            Some(v) => v.as_int().map(|n| Some(n.max(0) as usize)).map_err(|t| format!("{k} is {t}, not a whole number")),
        }
    };
    Ok((get("admit")?, get("prompt_tokens")?, get("drafts")?, get("step_tokens")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> StepFacts {
        StepFacts { decode_rows: 100, waiting: 3, waiting_tokens: 90, running: 100, max_seqs: 512, max_step_tokens: 2048, free_kv_permille: 900, ..Default::default() }
    }

    #[test]
    fn values_admit_on_every_nth_step_and_when_idle() {
        let mut p = Policy::values(Values { admit_every: 4, prompt_tokens: Some(256), drafts: 2, step_tokens: None });
        assert_eq!(p.choose(&facts()), StepChoice { admit: 0, prompt_tokens: 256, drafts: 2, step_tokens: 2048 });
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
        let mut p = Policy::new(Setup { name: "gather".into(), values: Values { drafts: 1, ..Default::default() }, script: Some(script.into()) }).unwrap();
        assert_eq!(p.choose(&facts()), StepChoice { admit: 0, prompt_tokens: usize::MAX, drafts: 1, step_tokens: 2048 });
        assert_eq!(p.choose(&StepFacts { steps_since_admission: 3, ..facts() }), StepChoice { admit: 3, prompt_tokens: 512, drafts: 1, step_tokens: 2048 });
        assert_eq!(p.errors, 0);
    }

    #[test]
    fn a_waiting_request_is_admitted_whatever_the_policy_says() {
        let mut p = Policy::new(Setup { script: Some("fn step(f) { #{admit: 0, prompt_tokens: 0, drafts: 99} }".into()), ..Default::default() }).unwrap();
        assert_eq!(p.choose(&facts()), StepChoice { admit: 0, prompt_tokens: 0, drafts: MAX_DRAFTS, step_tokens: 2048 });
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
        assert_eq!(s.values, Values { admit_every: 4, prompt_tokens: None, drafts: 0, step_tokens: None });
        assert!(serde_json::from_str::<Setup>(r#"{"valuez": {}}"#).is_err());
    }
}
