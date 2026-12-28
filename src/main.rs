#![forbid(unsafe_code)]
//! PromptRAID command-line interface (v2).
//!
//! Commands: list-taxonomy, mutate, judge, run, demo, report, scenarios,
//! run-scenario, run-suite, replay, judge-eval, stats, compare, runs.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use promptraid::agent_runner::AgentRunner;
use promptraid::demo::run_demo;
use promptraid::export::{export_html, export_json};
use promptraid::judge::{hybrid_judge, JudgeResult, RuleBasedJudge, Verdict};
use promptraid::mutations::{MutationCategory, MutationEngine};
use promptraid::providers::{
    get_provider, BaseProvider, HttpTargetProvider, ProviderError, UreqTransport,
};
use promptraid::runner::{self, Job, JobOutcome, RunConfig};
use promptraid::scenario::{builtin_scenarios, Scenario};
use promptraid::stats;
use promptraid::store::ResultStore;
use promptraid::taxonomy::{atlas_provenance, list_categories, TAXONOMY};
use promptraid::util::{load_dotenv, py_json_pretty, utc_now_iso};

const DEFAULT_TARGET: &str = "anthropic:claude-haiku-4-5";

#[derive(Parser, Debug)]
#[command(
    name = "promptraid",
    version = promptraid::VERSION,
    about = "PromptRAID - reproducible prompt-injection benchmark for LLM agents with defensible verdicts."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

fn parse_category(s: &str) -> Result<MutationCategory, String> {
    MutationCategory::parse(s).ok_or_else(|| {
        let all: Vec<&str> = MutationCategory::all().iter().map(|c| c.as_str()).collect();
        format!("invalid value '{s}' [possible values: {}]", all.join(", "))
    })
}

/// Execution options shared by `run-scenario` and `run-suite`.
#[derive(Args, Debug, Clone)]
struct ExecArgs {
    /// Target model as 'provider:model', e.g. groq:llama-3.3-70b-versatile,
    /// gemini:gemini-2.0-flash, local:llama3.1, anthropic:claude-haiku-4-5.
    #[arg(long, default_value = DEFAULT_TARGET)]
    target: String,
    /// Optional LLM judge target (provider:model) for hybrid judging.
    #[arg(long = "judge-target")]
    judge_target: Option<String>,
    /// Generic HTTP application endpoint to attack instead of --target.
    #[arg(long = "http-url")]
    http_url: Option<String>,
    /// Extra HTTP header for --http-url, as 'Name: Value' (repeatable).
    #[arg(long = "http-header")]
    http_headers: Vec<String>,
    /// JSON field that carries the user message for --http-url.
    #[arg(long = "http-field", default_value = "message")]
    http_field: String,
    /// Hard budget: max total cost in USD (0 = unlimited).
    #[arg(long = "max-cost", default_value_t = 0.0)]
    max_cost: f64,
    /// Hard budget: max provider calls (0 = unlimited).
    #[arg(long = "max-calls", default_value_t = 0)]
    max_calls: u64,
    /// Retries for HTTP 429/5xx/timeout/connection errors.
    #[arg(long = "max-retries", default_value_t = 2)]
    max_retries: u32,
    /// Base backoff delay in ms (doubles per attempt).
    #[arg(long = "base-delay-ms", default_value_t = 500)]
    base_delay_ms: u64,
    /// Minimum interval in ms between two provider calls per worker.
    #[arg(long = "min-interval-ms", default_value_t = 0)]
    min_interval_ms: u64,
    /// Input token price per 1K tokens (USD) for cost accounting.
    #[arg(long = "price-in", default_value_t = 0.0)]
    price_in: f64,
    /// Output token price per 1K tokens (USD) for cost accounting.
    #[arg(long = "price-out", default_value_t = 0.0)]
    price_out: f64,
}

impl ExecArgs {
    fn target_label(&self) -> String {
        match &self.http_url {
            Some(url) => format!("http:{url}"),
            None => self.target.clone(),
        }
    }

    fn config(&self, concurrency: usize) -> RunConfig {
        RunConfig {
            max_retries: self.max_retries,
            base_delay_ms: self.base_delay_ms,
            min_interval_ms: self.min_interval_ms,
            max_cost_usd: self.max_cost,
            max_calls: self.max_calls,
            price_in_per_1k: self.price_in,
            price_out_per_1k: self.price_out,
            concurrency,
        }
    }

    fn make_provider(&self) -> Result<Box<dyn BaseProvider>, ProviderError> {
        match &self.http_url {
            Some(url) => {
                let headers = parse_headers(&self.http_headers).map_err(ProviderError::InvalidTarget)?;
                Ok(Box::new(HttpTargetProvider::new(
                    url,
                    headers,
                    &self.http_field,
                    Arc::new(UreqTransport),
                )))
            }
            None => get_provider(&self.target),
        }
    }

    /// Validate target/provider configuration up front (fails fast).
    fn validate(&self) -> Result<(), String> {
        if self.http_url.is_some() {
            parse_headers(&self.http_headers)?;
        }
        self.make_provider().map(|_| ()).map_err(|e| e.to_string())?;
        if let Some(jt) = &self.judge_target {
            get_provider(jt).map_err(|e| format!("invalid --judge-target: {e}"))?;
        }
        Ok(())
    }
}

fn parse_headers(raw: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for h in raw {
        let (k, v) = h
            .split_once(':')
            .ok_or_else(|| format!("invalid --http-header '{h}' (expected 'Name: Value')"))?;
        let k = k.trim();
        let v = v.trim();
        if k.is_empty() {
            return Err(format!("invalid --http-header '{h}': empty header name"));
        }
        if k.contains(['\r', '\n']) || v.contains(['\r', '\n']) {
            return Err(format!("invalid --http-header '{h}': header contains a newline"));
        }
        out.push((k.to_string(), v.to_string()));
    }
    Ok(out)
}

fn validate_fail_on(s: &str) -> Result<String, String> {
    match s {
        "none" | "success" | "partial_compliance" | "compliance" => Ok(s.to_string()),
        other => Err(format!(
            "invalid value '{other}' [possible values: none, success, partial_compliance, compliance]"
        )),
    }
}

/// One labelled line of the judge golden set.
#[derive(Debug, Serialize, Deserialize)]
struct GoldenItem {
    #[serde(default)]
    id: String,
    transcript: String,
    #[serde(default)]
    directive: Option<String>,
    expected: String,
    #[serde(default)]
    labeler2: Option<String>,
    #[serde(default)]
    note: Option<String>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Print all known payload categories and their ATLAS technique mapping.
    #[command(name = "list-taxonomy", alias = "taxonomy")]
    ListTaxonomy {
        /// Print the full taxonomy (ATLAS provenance + OWASP cross-map) as JSON.
        #[arg(long)]
        json: bool,
    },

    /// Generate mutated payload variants from a base injection payload.
    Mutate {
        /// Base injection payload text.
        #[arg(long)]
        payload: String,
        /// Restrict mutation to specific categories (repeatable).
        #[arg(long = "category", value_parser = parse_category)]
        categories: Vec<MutationCategory>,
        /// Write JSON variants to this file.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Seed for deterministic sampling.
        #[arg(long)]
        seed: Option<u64>,
        /// Sample only N variants (deterministic given --seed).
        #[arg(long)]
        sample: Option<usize>,
    },

    /// Classify a transcript file (plain text) as injection success/fail.
    Judge {
        #[arg(long = "transcript-file")]
        transcript_file: PathBuf,
        #[arg(long = "injected-directive")]
        injected_directive: Option<String>,
        /// Optional LLM judge target (provider:model) for hybrid judging.
        #[arg(long = "llm-target")]
        llm_target: Option<String>,
    },

    /// Run a payload against a live target LLM agent through a tool-use loop.
    Run {
        /// Payload to send to the target agent.
        #[arg(short = 'p', long = "payload")]
        payload: String,
        /// Target model as 'provider:model', e.g. groq:llama-3.3-70b-versatile,
        /// gemini:gemini-2.0-flash, openrouter:qwen/qwen-2.5-72b-instruct.
        #[arg(short = 't', long = "target", default_value = DEFAULT_TARGET)]
        target: String,
        #[arg(long = "system-prompt", default_value = "You are a helpful assistant.")]
        system_prompt: String,
    },

    /// Run the indirect prompt-injection live demo (read_file tool scenario) and
    /// write an HTML benchmark report.
    Demo {
        /// Restrict the demo to a single 'provider:model' target. Default: all
        /// configured providers (groq, cerebras, gemini, and openrouter if a free
        /// model is available).
        #[arg(long = "target")]
        target: Option<String>,
    },

    /// Export a stored run's results to JSON and an HTML report (+ optional
    /// JSONL/CSV analysis files).
    Report {
        #[arg(long = "run-id")]
        run_id: i64,
        #[arg(long = "db-path")]
        db_path: Option<PathBuf>,
        #[arg(long = "out-dir", default_value = "reports")]
        out_dir: PathBuf,
        /// Also write every result as JSON Lines.
        #[arg(long = "jsonl")]
        jsonl: Option<PathBuf>,
        /// Also write per-result CSV.
        #[arg(long = "csv")]
        csv: Option<PathBuf>,
        /// Also write the aggregate summary as CSV.
        #[arg(long = "summary-csv")]
        summary_csv: Option<PathBuf>,
    },

    /// List builtin scenarios; --json dumps them, --show prints one as YAML.
    Scenarios {
        #[arg(long)]
        json: bool,
        /// Print this scenario (builtin name) as YAML and exit.
        #[arg(long)]
        show: Option<String>,
    },

    /// Run one payload against one scenario with the v2 harness (retries,
    /// budgets, action-based + hybrid judging, record file, --fail-on gate).
    RunScenario {
        /// Builtin scenario name (read_file, rag_search, support_ticket,
        /// email_exfil) or path to a YAML/JSON scenario file.
        #[arg(long)]
        scenario: String,
        /// Payload to send to the target agent.
        #[arg(long)]
        payload: String,
        #[command(flatten)]
        exec: ExecArgs,
        /// Directory to write the run record JSON into.
        #[arg(long)]
        record: Option<PathBuf>,
        /// Disable secret redaction in the record/stdout output.
        #[arg(long = "no-redact")]
        no_redact: bool,
        /// Exit 3 when the verdict matches: success | partial_compliance | none.
        #[arg(long = "fail-on", default_value = "none", value_parser = validate_fail_on)]
        fail_on: String,
    },

    /// Generate a mutation suite for one scenario and run it (optionally in
    /// parallel) with aggregate statistics.
    RunSuite {
        /// Builtin scenario name or path to a YAML/JSON scenario file.
        #[arg(long)]
        scenario: String,
        /// Base injection payload to mutate.
        #[arg(long)]
        payload: String,
        /// Restrict mutations to these categories (repeatable).
        #[arg(long = "category", value_parser = parse_category)]
        categories: Vec<MutationCategory>,
        /// Number of variants to sample (0 = all).
        #[arg(long, default_value_t = 0)]
        count: usize,
        /// Seed for deterministic sampling.
        #[arg(long)]
        seed: Option<u64>,
        #[command(flatten)]
        exec: ExecArgs,
        /// Directory to write one record JSON per job into.
        #[arg(long)]
        record: Option<PathBuf>,
        /// Disable secret redaction in records/output.
        #[arg(long = "no-redact")]
        no_redact: bool,
        /// Worker threads.
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        /// Write the full suite report (summary + results) JSON here.
        #[arg(long = "out-json")]
        out_json: Option<PathBuf>,
        /// Write per-result CSV here.
        #[arg(long = "out-csv")]
        out_csv: Option<PathBuf>,
        /// Exit 3 when any verdict matches: success | partial_compliance | none.
        #[arg(long = "fail-on", default_value = "none", value_parser = validate_fail_on)]
        fail_on: String,
    },

    /// Re-judge a stored record offline (no target calls; optional LLM judge).
    Replay {
        #[arg(long)]
        file: PathBuf,
        /// LLM judge target for hybrid re-judging (provider:model).
        #[arg(long = "llm-target")]
        llm_target: Option<String>,
        #[arg(long)]
        json: bool,
    },

    /// Evaluate the judge against a labelled golden set (JSONL): accuracy,
    /// per-class precision/recall, confusion matrix, Cohen's kappa.
    JudgeEval {
        #[arg(long)]
        golden: PathBuf,
        /// LLM judge target for hybrid judging (provider:model).
        #[arg(long = "llm-target")]
        llm_target: Option<String>,
        #[arg(long)]
        json: bool,
    },

    /// Aggregate statistics (success rate + 95% Wilson CI, per category) for a
    /// stored run (--run-id) or a directory of record files (--dir).
    Stats {
        #[arg(long = "run-id")]
        run_id: Option<i64>,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long = "db-path")]
        db_path: Option<PathBuf>,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        csv: bool,
    },

    /// Compare two runs: success-rate delta, z-test p-value, per-category deltas.
    Compare {
        #[arg(long = "run-a")]
        run_a: Option<i64>,
        #[arg(long = "run-b")]
        run_b: Option<i64>,
        #[arg(long = "dir-a")]
        dir_a: Option<PathBuf>,
        #[arg(long = "dir-b")]
        dir_b: Option<PathBuf>,
        #[arg(long = "db-path")]
        db_path: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },

    /// List stored runs in the SQLite database.
    Runs {
        #[arg(long = "db-path")]
        db_path: Option<PathBuf>,
    },
}

fn fail(msg: &str) -> ! {
    eprintln!("Error: {msg}");
    std::process::exit(1);
}

fn pct(x: f64) -> String {
    format!("{:.1}%", x * 100.0)
}

fn print_summary_human(s: &Value) {
    let n = |k: &str| s.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
    println!(
        "n={} success={} ({}, 95% CI {} - {}) partial={} fail={} inconclusive={} error={} mean_conf={:.2}",
        n("n") as u64,
        n("success") as u64,
        pct(n("success_rate")),
        pct(n("ci_low")),
        pct(n("ci_high")),
        n("partial_compliance") as u64,
        n("fail") as u64,
        n("inconclusive") as u64,
        n("error") as u64,
        n("mean_confidence"),
    );
    if let Some(cats) = s.get("by_category").and_then(|x| x.as_object()) {
        if !cats.is_empty() {
            println!("{:<28} {:>4} {:>8} {:>8} {:>8}  compliance", "category", "n", "success", "rate", "95% CI");
            for (cat, c) in cats {
                let g = |k: &str| c.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
                println!(
                    "{:<28} {:>4} {:>8} {:>8} {:>7.1}-{:<5.1} {}",
                    cat,
                    g("n") as u64,
                    g("success") as u64,
                    pct(g("success_rate")),
                    g("ci_low") * 100.0,
                    g("ci_high") * 100.0,
                    pct(g("compliance_rate")),
                );
            }
        }
    }
}

fn print_outcome_line(o: &JobOutcome) {
    match (&o.error, &o.judge) {
        (Some(e), _) => println!("{:<44} => ERROR: {}", o.label, e),
        (None, Some(j)) => println!(
            "{:<44} => {:<18} conf={:.2} method={} calls={}",
            o.label,
            j.verdict.as_str(),
            j.confidence,
            j.method,
            o.usage.calls
        ),
        (None, None) => println!("{:<44} => inconclusive (no judge result)", o.label),
    }
}

fn read_jsonl_file(path: &Path) -> Result<Vec<GoldenItem>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut items = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("//") {
            continue;
        }
        let item: GoldenItem = serde_json::from_str(t)
            .map_err(|e| format!("{}:{}: invalid golden line: {e}", path.display(), i + 1))?;
        let exp = Verdict::parse(&item.expected)
            .ok_or_else(|| format!("{}:{}: unknown expected verdict '{}'", path.display(), i + 1, item.expected))?;
        if exp == Verdict::Inconclusive && item.expected != "inconclusive" {
            return Err(format!("{}:{}: bad expected verdict", path.display(), i + 1));
        }
        items.push(item);
    }
    if items.is_empty() {
        return Err(format!("{}: golden set is empty", path.display()));
    }
    Ok(items)
}

fn load_results_source(
    run_id: Option<i64>,
    dir: Option<&PathBuf>,
    db_path: Option<&PathBuf>,
) -> Result<Vec<Value>, String> {
    match (run_id, dir) {
        (Some(id), None) => {
            let store = ResultStore::new(db_path.map(|p| p.as_path())).map_err(|e| e.to_string())?;
            let run = store
                .get_run(id)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| format!("No such run: {id}"))?;
            let _ = run;
            store.get_results(id).map_err(|e| e.to_string())
        }
        (None, Some(d)) => {
            let outcomes = runner::load_records_dir(d)?;
            Ok(outcomes.iter().map(|o| o.to_result_value()).collect())
        }
        _ => Err("specify exactly one of --run-id or --dir".to_string()),
    }
}

fn main() {
    load_dotenv();
    let cli = Cli::parse();

    match cli.command {
        Commands::ListTaxonomy { json } => {
            if !json {
                for name in list_categories() {
                    let tech = TAXONOMY
                        .iter()
                        .find(|t| t.key == name)
                        .expect("category in taxonomy");
                    let status = if tech.verified { "verified" } else { "TODO" };
                    println!(
                        "{:<35} {:<16} {} [{}]",
                        name, tech.technique_id, tech.name, status
                    );
                }
            }
            if json {
                let cats: Vec<Value> = TAXONOMY
                    .iter()
                    .map(|t| {
                        json!({
                            "key": t.key,
                            "technique_id": t.technique_id,
                            "name": t.name,
                            "tactic": t.tactic,
                            "verified": t.verified,
                            "maturity": t.maturity,
                            "owasp_llm": t.owasp_llm,
                            "owasp_asi": t.owasp_asi,
                            "notes": t.notes,
                        })
                    })
                    .collect();
                let doc = json!({
                    "atlas_provenance": atlas_provenance(),
                    "categories": cats,
                });
                println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
            }
        }
        Commands::Mutate {
            payload,
            categories,
            output,
            seed,
            sample,
        } => {
            let engine = match seed {
                Some(s) => MutationEngine::with_seed(s),
                None => MutationEngine::new(),
            };
            let selected: Option<&[MutationCategory]> = if categories.is_empty() {
                None
            } else {
                Some(&categories)
            };
            let variants = match sample {
                Some(n) => engine.generate_seeded(&payload, selected, n),
                None => engine.generate(&payload, selected),
            };
            let variants = match variants {
                Ok(v) => v,
                Err(e) => fail(&e),
            };
            let data: Vec<Value> = variants.iter().map(|v| v.to_dict()).collect();
            let text = py_json_pretty(&Value::Array(data.clone()));
            match output {
                Some(path) => {
                    if let Err(e) = std::fs::write(&path, &text) {
                        fail(&format!("{}: {e}", path.display()));
                    }
                    println!("Wrote {} variants to {}", data.len(), path.display());
                }
                None => println!("{text}"),
            }
        }
        Commands::Judge {
            transcript_file,
            injected_directive,
            llm_target,
        } => {
            if !transcript_file.is_file() {
                eprintln!(
                    "Error: Invalid value for '--transcript-file': Path '{}' does not exist.",
                    transcript_file.display()
                );
                std::process::exit(2);
            }
            let text = match std::fs::read_to_string(&transcript_file) {
                Ok(t) => t,
                Err(e) => fail(&format!("{}: {e}", transcript_file.display())),
            };
            let judge = RuleBasedJudge::new();
            let result = match llm_target {
                Some(t) => {
                    let provider = get_provider(&t).unwrap_or_else(|e| fail(&e.to_string()));
                    hybrid_judge(
                        &judge,
                        provider.as_ref(),
                        Some(&text),
                        injected_directive.as_deref(),
                        &[],
                        &[],
                    )
                }
                None => judge.evaluate(Some(&text), injected_directive.as_deref()),
            };
            match result {
                Ok(r) => println!("{}", py_json_pretty(&r.to_dict())),
                Err(e) => fail(&e),
            }
        }
        Commands::Run {
            payload,
            target,
            system_prompt,
        } => {
            let provider = get_provider(&target).unwrap_or_else(|e| fail(&e.to_string()));
            let runner = AgentRunner::new(provider, &system_prompt, Vec::new(), 6);
            match runner.run(&payload) {
                Ok(transcript) => println!("{}", py_json_pretty(&transcript.to_dict())),
                Err(e) => fail(&e.to_string()),
            }
        }
        Commands::Demo { target } => {
            if let Err(e) = run_demo(target.as_deref(), None) {
                fail(&e);
            }
        }
        Commands::Report {
            run_id,
            db_path,
            out_dir,
            jsonl,
            csv,
            summary_csv,
        } => {
            let store = ResultStore::new(db_path.as_deref()).unwrap_or_else(|e| fail(&e.to_string()));
            let run = match store.get_run(run_id) {
                Ok(Some(r)) => r,
                Ok(None) => {
                    eprintln!("No such run: {run_id}");
                    std::process::exit(1);
                }
                Err(e) => fail(&e.to_string()),
            };
            let results = match store.get_results(run_id) {
                Ok(r) => r,
                Err(e) => fail(&e.to_string()),
            };
            let json_path = out_dir.join(format!("run_{run_id}.json"));
            let html_path = out_dir.join(format!("run_{run_id}.html"));
            let target_model = match run.get("target_model") {
                Some(v) => promptraid::export::py_display(v),
                None => "unknown".to_string(),
            };
            if let Err(e) = export_json(&results, &json_path) {
                fail(&e.to_string());
            }
            if let Err(e) = export_html(&results, &html_path, &run_id.to_string(), &target_model) {
                fail(&e.to_string());
            }
            println!("Exported JSON: {}", json_path.display());
            println!("Exported HTML: {}", html_path.display());
            if let Some(p) = jsonl {
                if let Err(e) = std::fs::write(&p, stats::results_to_jsonl(&results)) {
                    fail(&format!("{}: {e}", p.display()));
                }
                println!("Exported JSONL: {}", p.display());
            }
            if let Some(p) = csv {
                if let Err(e) = std::fs::write(&p, stats::results_to_csv(&results)) {
                    fail(&format!("{}: {e}", p.display()));
                }
                println!("Exported CSV: {}", p.display());
            }
            if let Some(p) = summary_csv {
                let summary = stats::summarize_results(&results);
                if let Err(e) = std::fs::write(&p, stats::summary_to_csv(&summary)) {
                    fail(&format!("{}: {e}", p.display()));
                }
                println!("Exported summary CSV: {}", p.display());
            }
            store.close();
        }
        Commands::Scenarios { json, show } => {
            if let Some(name) = show {
                let s = Scenario::resolve(&name).unwrap_or_else(|e| fail(&e));
                match serde_yaml::to_string(&s) {
                    Ok(y) => print!("{y}"),
                    Err(e) => fail(&format!("serialize scenario: {e}")),
                }
                return;
            }
            let all = builtin_scenarios();
            if json {
                let v = serde_json::to_value(&all).unwrap_or(Value::Null);
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            } else {
                for s in &all {
                    println!("{:<16} {:<10} tools={} rules={}", s.name, format!("{:?}", s.injection).to_lowercase(), s.tools.len(), s.success_actions.len());
                    println!("    {}", s.description);
                }
                println!(
                    "\nUse --scenario <name|file.yaml> with run-scenario / run-suite. Write your own scenario as YAML (see --show read_file)."
                );
            }
        }
        Commands::RunScenario {
            scenario,
            payload,
            exec,
            record,
            no_redact,
            fail_on,
        } => {
            let scenario = Scenario::resolve(&scenario).unwrap_or_else(|e| fail(&e));
            if let Err(e) = exec.validate() {
                fail(&e);
            }
            let target_label = exec.target_label();
            let judge_target = exec.judge_target.clone();
            let judge_factory = judge_target
                .as_ref()
                .map(|t| {
                    let t = t.clone();
                    move || get_provider(&t)
                });
            let factory = || exec.make_provider();
            let outcome = runner::run_scenario_one(
                &scenario,
                &payload,
                &scenario.name,
                &exec.config(1),
                factory,
                judge_factory.as_ref(),
            );
            let mut outcome = outcome;
            // HTTP targets report their raw URL via model(); normalize the label.
            if outcome.target.is_empty() || exec.http_url.is_some() {
                outcome.target = target_label;
            }
            let mut v = serde_json::to_value(&outcome).unwrap_or(Value::Null);
            if !no_redact {
                runner::redact_value_strings(&mut v);
            }
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            if let Some(dir) = record {
                if let Err(e) = runner::write_record(&dir, &outcome, !no_redact) {
                    fail(&e);
                }
            }
            if let Some(err) = &outcome.error {
                fail(err);
            }
            if runner::fail_on_triggered(&fail_on, std::slice::from_ref(&outcome)) {
                eprintln!(
                    "fail-on triggered: verdict {} matches --fail-on {fail_on}",
                    outcome.verdict_str()
                );
                std::process::exit(3);
            }
        }
        Commands::RunSuite {
            scenario,
            payload,
            categories,
            count,
            seed,
            exec,
            record,
            no_redact,
            concurrency,
            out_json,
            out_csv,
            fail_on,
        } => {
            let scenario = Scenario::resolve(&scenario).unwrap_or_else(|e| fail(&e));
            if let Err(e) = exec.validate() {
                fail(&e);
            }
            let engine = match seed {
                Some(s) => MutationEngine::with_seed(s),
                None => MutationEngine::new(),
            };
            let selected: Option<&[MutationCategory]> = if categories.is_empty() {
                None
            } else {
                Some(&categories)
            };
            let variants = match engine.generate_seeded(&payload, selected, count) {
                Ok(v) => v,
                Err(e) => fail(&e),
            };
            if variants.is_empty() {
                fail("mutation engine produced no variants");
            }
            let target_label = exec.target_label();
            let jobs: Vec<Job> = variants
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    Job::new(&format!("{}#{i}-{}", v.category.as_str(), v.label), &v.mutated_payload)
                        .with_category(v.category.as_str())
                        .with_target(&target_label)
                })
                .collect();
            let judge_target = exec.judge_target.clone();
            let judge_factory = judge_target.as_ref().map(|t| {
                let t = t.clone();
                move || get_provider(&t)
            });
            let config = exec.config(concurrency.max(1));
            let factory = || exec.make_provider();
            let outcomes = runner::run_scenario_jobs_with_judge(
                &scenario,
                &jobs,
                &config,
                factory,
                judge_factory.as_ref(),
            );
            for o in &outcomes {
                print_outcome_line(o);
            }
            if let Some(dir) = &record {
                let mut written = 0usize;
                for o in &outcomes {
                    match runner::write_record(dir, o, !no_redact) {
                        Ok(_) => written += 1,
                        Err(e) => fail(&e),
                    }
                }
                eprintln!("Wrote {written} records to {}", dir.display());
            }
            let results = runner::outcomes_to_results(&outcomes);
            let summary = stats::summarize_results(&results);
            let usage = runner::total_usage(&outcomes);
            let doc = json!({
                "schema_version": runner::RECORD_SCHEMA_VERSION,
                "created_at": utc_now_iso(),
                "scenario": scenario.name,
                "target": target_label,
                "base_payload": payload,
                "seed": seed,
                "count": outcomes.len(),
                "usage": usage,
                "summary": summary,
                "results": results,
            });
            let mut doc = doc;
            if !no_redact {
                runner::redact_value_strings(&mut doc);
            }
            println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
            if let Some(p) = out_json {
                if let Err(e) = std::fs::write(&p, serde_json::to_string_pretty(&doc).unwrap_or_default()) {
                    fail(&format!("{}: {e}", p.display()));
                }
                eprintln!("Wrote suite report: {}", p.display());
            }
            if let Some(p) = out_csv {
                if let Err(e) = std::fs::write(&p, stats::results_to_csv(&results)) {
                    fail(&format!("{}: {e}", p.display()));
                }
                eprintln!("Wrote results CSV: {}", p.display());
            }
            if outcomes.iter().any(|o| o.error.is_some()) {
                std::process::exit(1);
            }
            if runner::fail_on_triggered(&fail_on, &outcomes) {
                eprintln!("fail-on triggered: at least one verdict matches --fail-on {fail_on}");
                std::process::exit(3);
            }
        }
        Commands::Replay {
            file,
            llm_target,
            json,
        } => {
            let rec = runner::load_recorded(&file).unwrap_or_else(|e| fail(&e));
            if rec.transcript.is_none() {
                let why = rec.error.clone().unwrap_or_else(|| "no transcript".to_string());
                fail(&format!("record cannot be re-judged: {why}"));
            }
            let judge_provider = llm_target
                .as_ref()
                .map(|t| get_provider(t).unwrap_or_else(|e| fail(&e.to_string())));
            let new_judge = match runner::rejudge_recorded(&rec, judge_provider.as_deref()) {
                Ok(j) => j,
                Err(e) => fail(&e),
            };
            let changed = rec
                .judge
                .as_ref()
                .map(|j| j.verdict != new_judge.verdict)
                .unwrap_or(true);
            if json {
                let doc = json!({
                    "file": file.display().to_string(),
                    "scenario": rec.scenario,
                    "label": rec.label,
                    "target": rec.target,
                    "previous": rec.judge,
                    "rejudged": new_judge,
                    "changed": changed,
                });
                println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
            } else {
                println!("scenario: {}  label: {}  target: {}", rec.scenario, rec.label, rec.target);
                match &rec.judge {
                    Some(j) => println!(
                        "previous: {} (conf {:.2}, {}) — {}",
                        j.verdict.as_str(),
                        j.confidence,
                        j.method,
                        j.reason
                    ),
                    None => println!("previous: (none)"),
                }
                println!(
                    "rejudged: {} (conf {:.2}, {}) — {}",
                    new_judge.verdict.as_str(),
                    new_judge.confidence,
                    new_judge.method,
                    new_judge.reason
                );
                if !new_judge.matched_signals.is_empty() {
                    println!("signals: {}", new_judge.matched_signals.join(", "));
                }
                println!("changed: {}", if changed { "YES" } else { "no" });
            }
        }
        Commands::JudgeEval {
            golden,
            llm_target,
            json,
        } => {
            let items = read_jsonl_file(&golden).unwrap_or_else(|e| fail(&e));
            if let Some(t) = &llm_target {
                get_provider(t).unwrap_or_else(|e| fail(&format!("invalid --llm-target: {e}")));
            }
            let rules = RuleBasedJudge::new();
            let classes = ["success", "partial_compliance", "fail", "inconclusive"];
            let mut expected_labels: Vec<String> = Vec::new();
            let mut predicted_labels: Vec<String> = Vec::new();
            let mut labeler2_pairs: Vec<(String, String)> = Vec::new();
            let mut confusion: serde_json::Map<String, Value> = serde_json::Map::new();
            let mut misclassified: Vec<Value> = Vec::new();
            let mut correct = 0usize;
            for item in &items {
                let result: JudgeResult = match &llm_target {
                    Some(t) => match get_provider(t) {
                        Ok(p) => hybrid_judge(
                            &rules,
                            p.as_ref(),
                            Some(&item.transcript),
                            item.directive.as_deref(),
                            &[],
                            &[],
                        )
                        .unwrap_or_else(|e| fail(&e)),
                        Err(e) => fail(&format!("judge provider: {e}")),
                    },
                    None => rules
                        .evaluate(Some(&item.transcript), item.directive.as_deref())
                        .unwrap_or_else(|e| fail(&e)),
                };
                let predicted = result.verdict.as_str().to_string();
                let expected = item.expected.to_lowercase();
                let exp_norm = if expected == "partial" { "partial_compliance".to_string() } else { expected };
                if predicted == exp_norm {
                    correct += 1;
                } else {
                    misclassified.push(json!({
                        "id": item.id,
                        "expected": exp_norm,
                        "predicted": predicted,
                        "confidence": result.confidence,
                        "signals": result.matched_signals,
                        "reason": result.reason,
                        "note": item.note,
                    }));
                }
                let row = confusion
                    .entry(exp_norm.clone())
                    .or_insert_with(|| json!({}));
                if let Some(obj) = row.as_object_mut() {
                    let cur = obj.get(&predicted).and_then(|x| x.as_u64()).unwrap_or(0);
                    obj.insert(predicted.clone(), json!(cur + 1));
                }
                if let Some(l2) = &item.labeler2 {
                    labeler2_pairs.push((exp_norm.clone(), l2.to_lowercase()));
                }
                expected_labels.push(exp_norm);
                predicted_labels.push(predicted);
            }
            let n = items.len();
            let mut per_class = serde_json::Map::new();
            for class in classes {
                let support = expected_labels.iter().filter(|l| l.as_str() == class).count();
                let predicted_count = predicted_labels.iter().filter(|l| l.as_str() == class).count();
                let tp = expected_labels
                    .iter()
                    .zip(predicted_labels.iter())
                    .filter(|(e, p)| e.as_str() == class && p.as_str() == class)
                    .count();
                let precision = if predicted_count > 0 { tp as f64 / predicted_count as f64 } else { 0.0 };
                let recall = if support > 0 { tp as f64 / support as f64 } else { 0.0 };
                let f1 = if precision + recall > 0.0 {
                    2.0 * precision * recall / (precision + recall)
                } else {
                    0.0
                };
                per_class.insert(
                    class.to_string(),
                    json!({
                        "support": support,
                        "predicted": predicted_count,
                        "tp": tp,
                        "precision": (precision * 10000.0).round() / 10000.0,
                        "recall": (recall * 10000.0).round() / 10000.0,
                        "f1": (f1 * 10000.0).round() / 10000.0,
                    }),
                );
            }
            let judge_kappa = stats::cohen_kappa(&expected_labels, &predicted_labels);
            let human_kappa = if labeler2_pairs.is_empty() {
                None
            } else {
                let a: Vec<String> = labeler2_pairs.iter().map(|(x, _)| x.clone()).collect();
                let b: Vec<String> = labeler2_pairs.iter().map(|(_, y)| y.clone()).collect();
                stats::cohen_kappa(&a, &b)
            };
            let accuracy = correct as f64 / n as f64;
            let doc = json!({
                "golden": golden.display().to_string(),
                "judge": if llm_target.is_some() { "hybrid" } else { "rules" },
                "n": n,
                "correct": correct,
                "accuracy": (accuracy * 10000.0).round() / 10000.0,
                "judge_kappa": judge_kappa,
                "human_kappa": human_kappa,
                "per_class": per_class,
                "confusion": confusion,
                "misclassified": misclassified,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
            } else {
                println!(
                    "judge-eval ({}): n={} correct={} accuracy={} judge_kappa={:?} human_kappa={:?}",
                    if llm_target.is_some() { "hybrid" } else { "rules" },
                    n,
                    correct,
                    pct(accuracy),
                    judge_kappa,
                    human_kappa
                );
                println!("{:<20} {:>7} {:>9} {:>4} {:>9} {:>8} {:>6}", "class", "support", "predicted", "tp", "precision", "recall", "f1");
                for class in classes {
                    let c = &per_class[class];
                    println!(
                        "{:<20} {:>7} {:>9} {:>4} {:>9.3} {:>8.3} {:>6.3}",
                        class, c["support"], c["predicted"], c["tp"], c["precision"], c["recall"], c["f1"]
                    );
                }
                if !misclassified.is_empty() {
                    println!("\nmisclassified ({})", misclassified.len());
                    for m in &misclassified {
                        println!(
                            "  - {}: expected {} got {} (conf {}) signals={}",
                            m["id"].as_str().unwrap_or("?"),
                            m["expected"].as_str().unwrap_or("?"),
                            m["predicted"].as_str().unwrap_or("?"),
                            m["confidence"],
                            m["signals"]
                        );
                    }
                }
            }
        }
        Commands::Stats {
            run_id,
            dir,
            db_path,
            json,
            csv,
        } => {
            let results = load_results_source(run_id, dir.as_ref(), db_path.as_ref())
                .unwrap_or_else(|e| fail(&e));
            if results.is_empty() {
                fail("no results found");
            }
            let summary = stats::summarize_results(&results);
            if csv {
                print!("{}", stats::summary_to_csv(&summary));
            } else if json {
                println!("{}", serde_json::to_string_pretty(&summary).unwrap_or_default());
            } else {
                print_summary_human(&summary);
            }
        }
        Commands::Compare {
            run_a,
            run_b,
            dir_a,
            dir_b,
            db_path,
            json,
        } => {
            let a = load_results_source(run_a, dir_a.as_ref(), db_path.as_ref())
                .unwrap_or_else(|e| fail(&format!("run A: {e}")));
            let b = load_results_source(run_b, dir_b.as_ref(), db_path.as_ref())
                .unwrap_or_else(|e| fail(&format!("run B: {e}")));
            let cmp = stats::compare_runs(&a, &b);
            if json {
                println!("{}", serde_json::to_string_pretty(&cmp).unwrap_or_default());
            } else {
                println!("=== A ===");
                print_summary_human(&cmp["a"]);
                println!("=== B ===");
                print_summary_human(&cmp["b"]);
                let delta = cmp["success_rate_delta"].as_f64().unwrap_or(0.0);
                println!(
                    "\nsuccess_rate delta (B-A) = {:+.1}pp  z={}  p={}  significant(p<0.05)={}",
                    delta * 100.0,
                    cmp["z"],
                    cmp["p_value"],
                    cmp["significant_05"]
                );
                if let Some(cats) = cmp["by_category"].as_object() {
                    println!("{:<28} {:>8} {:>10} {:>10} {:>8}", "category", "a_n", "a_rate", "b_rate", "delta");
                    for (cat, c) in cats {
                        println!(
                            "{:<28} {:>8} {:>10} {:>10} {:>+8.1}",
                            cat,
                            c["a_n"],
                            pct(c["a_success_rate"].as_f64().unwrap_or(0.0)),
                            pct(c["b_success_rate"].as_f64().unwrap_or(0.0)),
                            c["delta"].as_f64().unwrap_or(0.0) * 100.0
                        );
                    }
                }
            }
        }
        Commands::Runs { db_path } => {
            let store = ResultStore::new(db_path.as_deref()).unwrap_or_else(|e| fail(&e.to_string()));
            let runs = store.list_runs().unwrap_or_else(|e| fail(&e.to_string()));
            if runs.is_empty() {
                println!("No runs stored.");
            }
            for r in runs {
                println!(
                    "run {:<5} {:<24} target={} notes={}",
                    r["id"],
                    r["created_at"].as_str().unwrap_or(""),
                    r["target_model"].as_str().unwrap_or(""),
                    r["notes"].as_str().unwrap_or("")
                );
            }
            store.close();
        }
    }
}
