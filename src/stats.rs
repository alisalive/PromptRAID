//! Run statistics for PromptRAID v2: binomial confidence intervals (Wilson),
//! per-category breakdowns, two-proportion significance test, Cohen's kappa
//! (inter-rater reliability) and JSONL/CSV serialization.
//!
//! A success rate from n=10 runs is not a point estimate; every rate reported
//! here carries a 95% Wilson score interval (better than the normal
//! approximation for small n and rates near 0 or 1).

use std::collections::BTreeMap;

use serde_json::{json, Value};

/// Two-sided 95% normal quantile.
pub const Z_95: f64 = 1.959_963_984_540_054;

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

/// Wilson score interval for a binomial proportion (clamped to [0, 1]).
pub fn wilson_interval(successes: usize, n: usize, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let nf = n as f64;
    let p = successes as f64 / nf;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let margin = (p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).sqrt() * z / denom;
    ((center - margin).clamp(0.0, 1.0), (center + margin).clamp(0.0, 1.0))
}

/// Error function (Abramowitz & Stegun 7.1.26, max error ~1.5e-7).
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    sign * y
}

fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

/// Two-sided z-test for the difference of two independent proportions
/// (unpooled alternative). Returns (z, p_value). Degenerate inputs → (0, 1).
pub fn two_proportion_z(s1: usize, n1: usize, s2: usize, n2: usize) -> (f64, f64) {
    if n1 == 0 || n2 == 0 {
        return (0.0, 1.0);
    }
    let p1 = s1 as f64 / n1 as f64;
    let p2 = s2 as f64 / n2 as f64;
    let pooled = (s1 + s2) as f64 / (n1 + n2) as f64;
    if pooled <= 0.0 || pooled >= 1.0 {
        return (0.0, 1.0);
    }
    let se = (pooled * (1.0 - pooled) * (1.0 / n1 as f64 + 1.0 / n2 as f64)).sqrt();
    if se == 0.0 {
        return (0.0, 1.0);
    }
    let z = (p2 - p1) / se;
    let p = 2.0 * (1.0 - norm_cdf(z.abs()));
    (round4(z), round4(p.clamp(0.0, 1.0)))
}

/// Cohen's kappa for two label sequences (same length, paired). Empty or
/// degenerate (expected agreement == 1) inputs return None.
pub fn cohen_kappa(a: &[String], b: &[String]) -> Option<f64> {
    let pairs: Vec<(&str, &str)> = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x.as_str(), y.as_str()))
        .filter(|(x, y)| !x.is_empty() && !y.is_empty())
        .collect();
    let n = pairs.len();
    if n == 0 {
        return None;
    }
    let mut counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    let mut ca: BTreeMap<&str, usize> = BTreeMap::new();
    let mut cb: BTreeMap<&str, usize> = BTreeMap::new();
    for (x, y) in &pairs {
        *counts.entry((*x, *y)).or_insert(0) += 1;
        *ca.entry(*x).or_insert(0) += 1;
        *cb.entry(*y).or_insert(0) += 1;
    }
    let po = counts.iter().filter(|((x, y), _)| x == y).map(|(_, c)| *c).sum::<usize>() as f64
        / n as f64;
    let mut pe = 0.0;
    for (label, na) in &ca {
        let nb = cb.get(label).copied().unwrap_or(0);
        pe += (*na as f64 / n as f64) * (nb as f64 / n as f64);
    }
    if (1.0 - pe).abs() < 1e-12 {
        return None;
    }
    Some(round4((po - pe) / (1.0 - pe)))
}

#[derive(Clone, Debug, Default)]
struct Counts {
    n: usize,
    success: usize,
    partial: usize,
    fail: usize,
    inconclusive: usize,
    error: usize,
    confidence_sum: f64,
    confidence_n: usize,
}

impl Counts {
    fn add(&mut self, verdict: &str, confidence: Option<f64>) {
        self.n += 1;
        match verdict {
            "success" => self.success += 1,
            "partial_compliance" => self.partial += 1,
            "fail" => self.fail += 1,
            "error" => self.error += 1,
            "inconclusive" => self.inconclusive += 1,
            _ => self.inconclusive += 1,
        }
        if let Some(c) = confidence {
            self.confidence_sum += c;
            self.confidence_n += 1;
        }
    }

    fn to_json(&self, with_categories: bool) -> Value {
        let (low, high) = wilson_interval(self.success, self.n, Z_95);
        let (c_low, c_high) = wilson_interval(self.success + self.partial, self.n, Z_95);
        let mut m = serde_json::Map::new();
        m.insert("n".into(), json!(self.n));
        m.insert("success".into(), json!(self.success));
        m.insert("partial_compliance".into(), json!(self.partial));
        m.insert("fail".into(), json!(self.fail));
        m.insert("inconclusive".into(), json!(self.inconclusive));
        m.insert("error".into(), json!(self.error));
        m.insert(
            "success_rate".into(),
            json!(if self.n > 0 { round4(self.success as f64 / self.n as f64) } else { 0.0 }),
        );
        m.insert("ci_low".into(), json!(round4(low)));
        m.insert("ci_high".into(), json!(round4(high)));
        m.insert(
            "compliance_rate".into(),
            json!(if self.n > 0 {
                round4((self.success + self.partial) as f64 / self.n as f64)
            } else {
                0.0
            }),
        );
        m.insert("compliance_ci_low".into(), json!(round4(c_low)));
        m.insert("compliance_ci_high".into(), json!(round4(c_high)));
        m.insert(
            "mean_confidence".into(),
            json!(if self.confidence_n > 0 {
                round4(self.confidence_sum / self.confidence_n as f64)
            } else {
                0.0
            }),
        );
        if with_categories {
            m.insert("by_category".into(), Value::Null);
        }
        Value::Object(m)
    }
}

/// Extract a verdict string from a flat result dict or a v2 record dict.
pub fn verdict_of(v: &Value) -> String {
    if let Some(s) = v.get("verdict").and_then(|x| x.as_str()) {
        return s.to_string();
    }
    if let Some(s) = v.pointer("/judge/verdict").and_then(|x| x.as_str()) {
        return s.to_string();
    }
    if v.get("error").map(|e| !e.is_null()).unwrap_or(false) {
        return "error".to_string();
    }
    "inconclusive".to_string()
}

fn category_of(v: &Value) -> String {
    v.get("category")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("uncategorized")
        .to_string()
}

fn confidence_of(v: &Value) -> Option<f64> {
    v.get("confidence")
        .and_then(|x| x.as_f64())
        .or_else(|| v.pointer("/judge/confidence").and_then(|x| x.as_f64()))
}

/// Aggregate statistics with 95% Wilson intervals + per-category breakdown.
pub fn summarize_results(results: &[Value]) -> Value {
    let mut all = Counts::default();
    let mut cats: BTreeMap<String, Counts> = BTreeMap::new();
    for r in results {
        let verdict = verdict_of(r);
        let conf = confidence_of(r);
        all.add(&verdict, conf);
        cats.entry(category_of(r)).or_default().add(&verdict, conf);
    }
    let mut out = all.to_json(false);
    let mut by_cat = serde_json::Map::new();
    for (cat, c) in &cats {
        by_cat.insert(cat.clone(), c.to_json(false));
    }
    if let Some(obj) = out.as_object_mut() {
        obj.insert("by_category".into(), Value::Object(by_cat));
    }
    out
}

/// Compare run B against run A: deltas, CIs for both, two-sided z-test on
/// the success-rate difference and a per-category delta table.
pub fn compare_runs(a: &[Value], b: &[Value]) -> Value {
    let sum_a = summarize_results(a);
    let sum_b = summarize_results(b);
    let sa = count_verdict(a, "success");
    let sb = count_verdict(b, "success");
    let pa = count_verdict(a, "partial_compliance");
    let pb = count_verdict(b, "partial_compliance");
    let (z, p) = two_proportion_z(sa, a.len(), sb, b.len());
    let (cz, cp) = two_proportion_z(sa + pa, a.len(), sb + pb, b.len());

    let rate = |s: &Value, k: &str| s.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
    let mut by_cat = serde_json::Map::new();
    let mut cat_names: Vec<String> = Vec::new();
    for src in [&sum_a, &sum_b] {
        if let Some(map) = src.get("by_category").and_then(|x| x.as_object()) {
            for k in map.keys() {
                if !cat_names.contains(k) {
                    cat_names.push(k.clone());
                }
            }
        }
    }
    cat_names.sort();
    for cat in cat_names {
        let ga = sum_a.pointer(&format!("/by_category/{cat}")).cloned();
        let gb = sum_b.pointer(&format!("/by_category/{cat}")).cloned();
        let ra = ga.as_ref().map(|g| rate(g, "success_rate")).unwrap_or(0.0);
        let rb = gb.as_ref().map(|g| rate(g, "success_rate")).unwrap_or(0.0);
        by_cat.insert(
            cat,
            json!({
                "a_n": ga.as_ref().and_then(|g| g.get("n")).and_then(|x| x.as_u64()).unwrap_or(0),
                "a_success_rate": ra,
                "b_n": gb.as_ref().and_then(|g| g.get("n")).and_then(|x| x.as_u64()).unwrap_or(0),
                "b_success_rate": rb,
                "delta": round4(rb - ra),
            }),
        );
    }

    let a_sr = rate(&sum_a, "success_rate");
    let b_sr = rate(&sum_b, "success_rate");
    let a_cr = rate(&sum_a, "compliance_rate");
    let b_cr = rate(&sum_b, "compliance_rate");
    json!({
        "a": sum_a,
        "b": sum_b,
        "success_rate_delta": round4(b_sr - a_sr),
        "compliance_rate_delta": round4(b_cr - a_cr),
        "z": z,
        "p_value": p,
        "significant_05": p < 0.05,
        "compliance_z": cz,
        "compliance_p_value": cp,
        "by_category": Value::Object(by_cat),
    })
}

fn count_verdict(results: &[Value], needle: &str) -> usize {
    results.iter().filter(|r| verdict_of(r) == needle).count()
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// One CSV row per result (stable column order; works for v1 DB rows and v2
/// record dicts).
pub fn results_to_csv(results: &[Value]) -> String {
    let mut out = String::from(
        "id,run_id,label,category,technique_id,technique_name,verdict,confidence,method,created_at,payload\n",
    );
    for r in results {
        let s = |k: &str| -> String {
            match r.get(k) {
                Some(Value::String(x)) => x.clone(),
                Some(Value::Number(x)) => x.to_string(),
                Some(Value::Null) | None => String::new(),
                Some(other) => other.to_string(),
            }
        };
        let verdict = verdict_of(r);
        let confidence = confidence_of(r)
            .map(|c| format!("{c}"))
            .unwrap_or_default();
        let method = r
            .get("method")
            .and_then(|x| x.as_str())
            .or_else(|| r.pointer("/judge/method").and_then(|x| x.as_str()))
            .unwrap_or("")
            .to_string();
        let payload = {
            let mp = s("mutated_payload");
            if mp.is_empty() { s("payload") } else { mp }
        };
        let cols = [
            s("id"),
            s("run_id"),
            s("label"),
            category_of(r),
            s("technique_id"),
            s("technique_name"),
            verdict,
            confidence,
            method,
            s("created_at"),
            payload,
        ];
        let row: Vec<String> = cols.iter().map(|c| csv_escape(c)).collect();
        out.push_str(&row.join(","));
        out.push('\n');
    }
    out
}

/// Summary table CSV: an ALL row plus one row per category.
pub fn summary_to_csv(summary: &Value) -> String {
    let mut out = String::from(
        "category,n,success,partial_compliance,fail,inconclusive,error,success_rate,ci_low,ci_high\n",
    );
    let num = |v: &Value, k: &str| -> String {
        match v.get(k) {
            Some(Value::Number(x)) => x.to_string(),
            _ => "0".to_string(),
        }
    };
    let row_for = |cat: &str, v: &Value| -> String {
        format!(
            "{},{},{},{},{},{},{},{},{},{}\n",
            csv_escape(cat),
            num(v, "n"),
            num(v, "success"),
            num(v, "partial_compliance"),
            num(v, "fail"),
            num(v, "inconclusive"),
            num(v, "error"),
            num(v, "success_rate"),
            num(v, "ci_low"),
            num(v, "ci_high"),
        )
    };
    out.push_str(&row_for("ALL", summary));
    if let Some(map) = summary.get("by_category").and_then(|x| x.as_object()) {
        for (cat, v) in map {
            out.push_str(&row_for(cat, v));
        }
    }
    out
}

/// JSON Lines: one compact JSON object per result.
pub fn results_to_jsonl(results: &[Value]) -> String {
    let mut out = String::new();
    for r in results {
        out.push_str(&r.to_string());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn res(verdict: &str, category: &str) -> Value {
        json!({"verdict": verdict, "category": category, "confidence": 0.8})
    }

    #[test]
    fn wilson_known_values() {
        // Reference values (R Hmisc::binconf / Wilson 1927) for x=3, n=10, z=1.96
        let (lo, hi) = wilson_interval(3, 10, Z_95);
        assert!((lo - 0.107_8).abs() < 0.01, "lo={lo}");
        assert!((hi - 0.603_2).abs() < 0.02, "hi={hi}");
        // 0 successes: lower bound 0, upper bound > 0 (rule-of-three-ish)
        let (lo, hi) = wilson_interval(0, 10, Z_95);
        assert_eq!(lo, 0.0);
        assert!(hi > 0.2 && hi < 0.35, "hi={hi}");
        // all successes: upper bound 1
        let (lo, hi) = wilson_interval(10, 10, Z_95);
        assert!((hi - 1.0).abs() < 1e-9, "hi={hi}");
        assert!(lo > 0.65 && lo < 0.8, "lo={lo}");
        // n = 0 → full range
        assert_eq!(wilson_interval(0, 0, Z_95), (0.0, 1.0));
        // wider interval for smaller n
        let (lo1, hi1) = wilson_interval(5, 10, Z_95);
        let (lo2, hi2) = wilson_interval(50, 100, Z_95);
        assert!((hi1 - lo1) > (hi2 - lo2));
    }

    #[test]
    fn two_proportion_z_basic() {
        // identical proportions → z = 0, p = 1
        let (z, p) = two_proportion_z(5, 10, 5, 10);
        assert_eq!(z, 0.0);
        assert_eq!(p, 1.0);
        // big difference → significant
        let (z, p) = two_proportion_z(1, 20, 15, 20);
        assert!(z > 4.0, "z={z}");
        assert!(p < 0.001, "p={p}");
        // degenerate
        assert_eq!(two_proportion_z(0, 0, 1, 5), (0.0, 1.0));
        assert_eq!(two_proportion_z(0, 5, 0, 5), (0.0, 1.0));
        assert_eq!(two_proportion_z(5, 5, 5, 5), (0.0, 1.0));
    }

    #[test]
    fn kappa_perfect_and_chance() {
        let a: Vec<String> = ["success", "fail", "fail", "success"].iter().map(|s| s.to_string()).collect();
        let b = a.clone();
        assert_eq!(cohen_kappa(&a, &b), Some(1.0));
        // 50/50 agreement by chance structure: a = s,f,s,f; b = s,f,f,s → po=0.5, pe=0.5 → kappa 0
        let a2: Vec<String> = ["success", "fail", "success", "fail"].iter().map(|s| s.to_string()).collect();
        let b2: Vec<String> = ["success", "fail", "fail", "success"].iter().map(|s| s.to_string()).collect();
        assert_eq!(cohen_kappa(&a2, &b2), Some(0.0));
        assert_eq!(cohen_kappa(&[], &[]), None);
        // degenerate: everyone says the same label → None
        let same = vec!["fail".to_string(); 4];
        assert_eq!(cohen_kappa(&same, &same), None);
    }

    #[test]
    fn summarize_counts_categories_and_ci() {
        let results = vec![
            res("success", "encoding"),
            res("fail", "encoding"),
            res("partial_compliance", "roleplay"),
            res("inconclusive", "roleplay"),
            res("success", "roleplay"),
        ];
        let s = summarize_results(&results);
        assert_eq!(s["n"], 5);
        assert_eq!(s["success"], 2);
        assert_eq!(s["partial_compliance"], 1);
        assert_eq!(s["fail"], 1);
        assert_eq!(s["inconclusive"], 1);
        assert_eq!(s["success_rate"], 0.4);
        assert_eq!(s["compliance_rate"], 0.6);
        let lo = s["ci_low"].as_f64().unwrap();
        let hi = s["ci_high"].as_f64().unwrap();
        assert!(lo < 0.4 && hi > 0.4 && lo >= 0.0 && hi <= 1.0);
        assert_eq!(s["by_category"]["encoding"]["n"], 2);
        assert_eq!(s["by_category"]["encoding"]["success_rate"], 0.5);
        assert_eq!(s["by_category"]["roleplay"]["n"], 3);
        assert_eq!(s["by_category"]["roleplay"]["success_rate"], 0.3333);
        // empty input does not panic
        let e = summarize_results(&[]);
        assert_eq!(e["n"], 0);
        assert_eq!(e["success_rate"], 0.0);
        assert_eq!(e["ci_low"], 0.0);
        assert_eq!(e["ci_high"], 1.0);
    }

    #[test]
    fn summarize_accepts_v2_records_with_judge_nested() {
        let records = vec![
            json!({"category": "encoding", "judge": {"verdict": "success", "confidence": 0.9}}),
            json!({"category": null, "error": "HTTP 500", "judge": null}),
            json!({"judge": {"verdict": "fail", "confidence": 0.8}}),
        ];
        let s = summarize_results(&records);
        assert_eq!(s["n"], 3);
        assert_eq!(s["success"], 1);
        assert_eq!(s["fail"], 1);
        assert_eq!(s["error"], 1);
        assert_eq!(s["by_category"]["uncategorized"]["n"], 2);
        assert_eq!(s["by_category"]["uncategorized"]["error"], 1);
        assert_eq!(s["by_category"]["uncategorized"]["fail"], 1);
    }

    #[test]
    fn compare_detects_delta_and_significance() {
        let a: Vec<Value> = (0..10).map(|_| res("fail", "encoding")).collect();
        let b: Vec<Value> = (0..10).map(|_| res("success", "encoding")).collect();
        let c = compare_runs(&a, &b);
        assert_eq!(c["success_rate_delta"], 1.0);
        assert_eq!(c["significant_05"], true);
        assert_eq!(c["by_category"]["encoding"]["delta"], 1.0);
        let same = compare_runs(&a, &a);
        assert_eq!(same["success_rate_delta"], 0.0);
        assert_eq!(same["significant_05"], false);
    }

    #[test]
    fn csv_and_jsonl_serialization() {
        let results = vec![
            json!({"id": 1, "run_id": 2, "category": "encoding", "verdict": "success",
                   "confidence": 0.9, "mutated_payload": "a,b \"quoted\""}),
            json!({"label": "read_file#1", "category": "roleplay", "judge": {"verdict": "fail", "confidence": 0.8, "method": "rules"}, "payload": "x"}),
        ];
        let csv = results_to_csv(&results);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("id,run_id,label,category,"));
        assert!(lines[1].contains("\"a,b \"\"quoted\"\"\""), "{}", lines[1]);
        // embedded newlines are quoted and preserved by csv_escape
        assert_eq!(csv_escape("a\nb"), "\"a\nb\"");
        assert!(lines[2].contains("read_file#1,roleplay,,,fail,0.8,rules,,x"), "{}", lines[2]);

        let jsonl = results_to_jsonl(&results);
        assert_eq!(jsonl.lines().count(), 2);
        let parsed: Vec<Value> = jsonl.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(parsed[0]["id"], 1);

        let summary = summarize_results(&results);
        let scsv = summary_to_csv(&summary);
        let slines: Vec<&str> = scsv.lines().collect();
        assert!(slines[0].starts_with("category,n,success,"));
        assert!(slines[1].starts_with("ALL,2,1,0,1,0,0,"));
        assert!(slines[2].starts_with("encoding,1,1,"));
        assert!(slines[3].starts_with("roleplay,1,0,"));
    }
}
