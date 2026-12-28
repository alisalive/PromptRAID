//! Render export fixtures for parity checks (tests/tools/export_parity.py).
//!
//! Usage:
//!   render_fixtures results <results.json> <out.html> <out.json> <run_id> <target_model>
//!   render_fixtures bench   <bench.json> <out.html>

use std::path::Path;

use serde_json::Value;

use promptraid::export::{export_benchmark_html, export_html, export_json};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: render_fixtures results|bench ...");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "results" => {
            if args.len() < 7 {
                eprintln!("usage: render_fixtures results <results.json> <out.html> <out.json> <run_id> <target_model>");
                std::process::exit(2);
            }
            let text = std::fs::read_to_string(&args[2]).expect("read results fixture");
            let v: Value = serde_json::from_str(&text).expect("parse results fixture");
            let results = v.as_array().cloned().unwrap_or_default();
            export_html(&results, Path::new(&args[3]), &args[5], &args[6]).expect("export_html");
            export_json(&results, Path::new(&args[4])).expect("export_json");
        }
        "bench" => {
            if args.len() < 4 {
                eprintln!("usage: render_fixtures bench <bench.json> <out.html>");
                std::process::exit(2);
            }
            let text = std::fs::read_to_string(&args[2]).expect("read bench fixture");
            let v: Value = serde_json::from_str(&text).expect("parse bench fixture");
            let summary_rows = v["summary_rows"].as_array().cloned().unwrap_or_default();
            let examples = v["examples"].as_array().cloned().unwrap_or_default();
            let injected = v["injected_payload"].as_str().unwrap_or("");
            export_benchmark_html(&summary_rows, &examples, injected, Path::new(&args[3]))
                .expect("export_benchmark_html");
        }
        other => {
            eprintln!("unknown mode {other}");
            std::process::exit(2);
        }
    }
}
