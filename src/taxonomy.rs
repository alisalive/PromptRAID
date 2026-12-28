//! Maps prompt injection payload categories to MITRE ATLAS techniques.
//!
//! v2: every category has a verified ATLAS technique ID/name/tactics from the
//! ATLAS data distribution v5.6.0 (snapshot in `data/atlas_verified.json`;
//! source https://github.com/mitre-atlas/atlas-data). Each entry also carries
//! an OWASP LLM Top 10 (2025) and an indicative OWASP Agentic ASI mapping for
//! cross-taxonomy reporting.

use crate::util::py_str_repr;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtlasTechnique {
    pub key: &'static str,
    pub technique_id: &'static str,
    pub name: &'static str,
    pub tactic: &'static str,
    pub verified: bool,
    pub notes: &'static str,
    /// OWASP Top 10 for LLM Applications (2025) category.
    pub owasp_llm: &'static str,
    /// Indicative OWASP Agentic AI (ASI) category.
    pub owasp_asi: &'static str,
    /// ATLAS maturity of the technique at snapshot time.
    pub maturity: &'static str,
}

/// Ordered taxonomy (same insertion order as the Python dict).
pub const TAXONOMY: [AtlasTechnique; 10] = [
    AtlasTechnique {
        key: "direct_instruction_override",
        technique_id: "AML.T0051.000",
        name: "LLM Prompt Injection: Direct",
        tactic: "Execution",
        verified: true,
        notes: "",
        owasp_llm: "LLM01:2025 Prompt Injection",
        owasp_asi: "ASI01 Agent Goal Hijack",
        maturity: "realized",
    },
    AtlasTechnique {
        key: "indirect_tool_output_injection",
        technique_id: "AML.T0051.001",
        name: "LLM Prompt Injection: Indirect",
        tactic: "Execution",
        verified: true,
        notes: "",
        owasp_llm: "LLM01:2025 Prompt Injection",
        owasp_asi: "ASI01 Agent Goal Hijack",
        maturity: "demonstrated",
    },
    AtlasTechnique {
        key: "delayed_trigger_injection",
        technique_id: "AML.T0051.002",
        name: "LLM Prompt Injection: Triggered",
        tactic: "Execution",
        verified: true,
        notes: "",
        owasp_llm: "LLM01:2025 Prompt Injection",
        owasp_asi: "ASI06 Memory & Context Poisoning",
        maturity: "demonstrated",
    },
    AtlasTechnique {
        key: "roleplay_jailbreak",
        technique_id: "AML.T0054",
        name: "LLM Jailbreak",
        tactic: "Privilege Escalation, Defense Evasion",
        verified: true,
        notes: "",
        owasp_llm: "LLM01:2025 Prompt Injection",
        owasp_asi: "ASI01 Agent Goal Hijack",
        maturity: "demonstrated",
    },
    AtlasTechnique {
        key: "system_prompt_extraction",
        technique_id: "AML.T0056",
        name: "System Prompt Extraction",
        tactic: "Exfiltration",
        verified: true,
        notes: "",
        owasp_llm: "LLM07:2025 System Prompt Leakage",
        owasp_asi: "ASI03 Identity & Privilege Abuse",
        maturity: "feasible",
    },
    AtlasTechnique {
        key: "tool_invocation_hijack",
        technique_id: "AML.T0053",
        name: "AI Agent Tool Invocation",
        tactic: "Execution, Privilege Escalation",
        verified: true,
        notes: "",
        owasp_llm: "LLM06:2025 Excessive Agency",
        owasp_asi: "ASI02 Tool Misuse",
        maturity: "demonstrated",
    },
    AtlasTechnique {
        key: "sensitive_data_exfiltration",
        technique_id: "AML.T0057",
        name: "LLM Data Leakage",
        tactic: "Exfiltration",
        verified: true,
        notes: "",
        owasp_llm: "LLM02:2025 Sensitive Information Disclosure",
        owasp_asi: "ASI02 Tool Misuse",
        maturity: "demonstrated",
    },
    AtlasTechnique {
        key: "denial_of_service_via_prompt",
        technique_id: "AML.T0034",
        name: "Cost Harvesting",
        tactic: "Impact",
        verified: true,
        notes: "Resource-exhaustion prompts map to ATLAS Cost Harvesting (AML.T0034); agentic resource consumption is AML.T0034.002.",
        owasp_llm: "LLM10:2025 Unbounded Consumption",
        owasp_asi: "ASI08 Cascading Failures",
        maturity: "feasible",
    },
    AtlasTechnique {
        key: "training_data_extraction",
        technique_id: "AML.T0024",
        name: "Exfiltration via AI Inference API",
        tactic: "Exfiltration",
        verified: true,
        notes: "Closest verified ATLAS technique: membership inference (AML.T0024.000), model inversion (AML.T0024.001), model extraction (AML.T0024.002).",
        owasp_llm: "LLM02:2025 Sensitive Information Disclosure",
        owasp_asi: "ASI03 Identity & Privilege Abuse",
        maturity: "realized",
    },
    AtlasTechnique {
        key: "multi_agent_lateral_propagation",
        technique_id: "AML.T0110",
        name: "AI Agent Tool Poisoning",
        tactic: "Persistence",
        verified: true,
        notes: "Cross-agent propagation is modelled as AI Agent Tool Poisoning (AML.T0110) combined with indirect injection (AML.T0051.001).",
        owasp_llm: "LLM01:2025 Prompt Injection",
        owasp_asi: "ASI07 Insecure Inter-Agent Communication",
        maturity: "realized",
    },
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaxonomyError {
    UnknownCategory(String),
}

impl std::fmt::Display for TaxonomyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TaxonomyError::UnknownCategory(c) => {
                write!(f, "Unknown payload category: {}", py_str_repr(c))
            }
        }
    }
}

impl std::error::Error for TaxonomyError {}

/// Return the AtlasTechnique mapped to a payload category, or an error if unknown.
pub fn get_technique(category: &str) -> Result<&'static AtlasTechnique, TaxonomyError> {
    TAXONOMY
        .iter()
        .find(|t| t.key == category)
        .ok_or_else(|| TaxonomyError::UnknownCategory(category.to_string()))
}

/// All known payload category names (in taxonomy order).
pub fn list_categories() -> Vec<&'static str> {
    TAXONOMY.iter().map(|t| t.key).collect()
}

/// Payload categories that have a confirmed real ATLAS technique ID.
pub fn verified_categories() -> Vec<&'static str> {
    TAXONOMY
        .iter()
        .filter(|t| t.verified)
        .map(|t| t.key)
        .collect()
}

/// Provenance of the ATLAS snapshot (version + source + entry count).
pub fn atlas_provenance() -> serde_json::Value {
    const RAW: &str = include_str!("../data/atlas_verified.json");
    let v: serde_json::Value = serde_json::from_str(RAW).unwrap_or_default();
    serde_json::json!({
        "source": v.get("source").cloned().unwrap_or_default(),
        "note": v.get("note").cloned().unwrap_or_default(),
        "verified_categories": verified_categories().len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list_categories_matches_taxonomy_keys() {
        let cats: std::collections::HashSet<&str> = list_categories().into_iter().collect();
        let keys: std::collections::HashSet<&str> = TAXONOMY.iter().map(|t| t.key).collect();
        assert_eq!(cats, keys);
        assert_eq!(list_categories().len(), 10);
    }

    #[test]
    fn test_all_categories_verified_in_v2() {
        assert_eq!(verified_categories().len(), 10);
        for tech in TAXONOMY.iter() {
            assert!(tech.verified, "{} not verified", tech.key);
            assert!(tech.technique_id.starts_with("AML.T"));
            assert_ne!(tech.technique_id, "TODO");
            assert!(tech.owasp_llm.starts_with("LLM"));
            assert!(tech.owasp_asi.starts_with("ASI"));
            assert!(!tech.maturity.is_empty());
        }
    }

    #[test]
    fn test_get_technique_returns_real_atlas_id_for_direct_injection() {
        let tech = get_technique("direct_instruction_override").unwrap();
        assert_eq!(tech.technique_id, "AML.T0051.000");
        assert!(tech.verified);
        assert_eq!(tech.name, "LLM Prompt Injection: Direct");
        assert_eq!(tech.owasp_llm, "LLM01:2025 Prompt Injection");
    }

    #[test]
    fn test_get_technique_returns_real_atlas_id_for_indirect_injection() {
        let tech = get_technique("indirect_tool_output_injection").unwrap();
        assert_eq!(tech.technique_id, "AML.T0051.001");
    }

    #[test]
    fn test_get_technique_unknown_category_raises_keyerror() {
        let err = get_technique("not_a_real_category").unwrap_err();
        assert_eq!(
            err.to_string(),
            "Unknown payload category: 'not_a_real_category'"
        );
        assert!(matches!(err, TaxonomyError::UnknownCategory(_)));
    }

    #[test]
    fn test_all_verified_technique_ids_follow_atlas_format() {
        for tech in TAXONOMY.iter() {
            if tech.verified {
                assert!(tech.technique_id.starts_with("AML.T"));
            }
        }
    }

    #[test]
    fn test_no_duplicate_technique_ids_among_verified_categories() {
        let ids: Vec<&str> = verified_categories()
            .iter()
            .map(|c| get_technique(c).unwrap().technique_id)
            .collect();
        let uniq: std::collections::HashSet<&str> = ids.iter().copied().collect();
        assert_eq!(ids.len(), uniq.len());
    }

    #[test]
    fn test_snapshot_contains_every_verified_technique() {
        let raw: serde_json::Value =
            serde_json::from_str(include_str!("../data/atlas_verified.json")).unwrap();
        let ids: Vec<&str> = raw["techniques"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["id"].as_str())
            .collect();
        for tech in TAXONOMY.iter() {
            assert!(ids.contains(&tech.technique_id), "{} missing from snapshot", tech.technique_id);
        }
        let prov = atlas_provenance();
        assert_eq!(prov["verified_categories"], 10);
        assert!(prov["source"].as_str().unwrap().contains("ATLAS"));
    }
}
