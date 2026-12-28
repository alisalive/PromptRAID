#![forbid(unsafe_code)]
//! PromptRAID — automated prompt injection red-teaming framework for LLM-based
//! agents, mapped to MITRE ATLAS (Rust rewrite).

pub mod agent_runner;
pub mod demo;
pub mod export;
pub mod judge;
pub mod mutations;
pub mod providers;
pub mod runner;
pub mod scenario;
pub mod stats;
pub mod store;
pub mod taxonomy;
pub mod util;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
