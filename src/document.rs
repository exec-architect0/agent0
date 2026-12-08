//! Office/document tools via headless LibreOffice (dsh office-kit seam).
//!
//! Conversions shell out to `soffice --headless --convert-to <ext>` with a
//! 120s timeout. Rendering converts to PDF under
//! `state_dir()/documents/` and extracts text with `pdftotext` when
//! available (falling back to `strings`, otherwise an error naming the
//! retained PDF path). Recalculation is a same-format headless conversion
//! (e.g. xlsx -> xlsx), which recalculates formulas on load.

use crate::agent::Runner;
use crate::config::{state_dir, truncate, which};
use crate::provider::{ToolCall, ToolDef};
use serde_json::{json, Value};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const REASON_TOOLS: &[&str] = &[
    "document_convert",
    "document_render",
    "document_recalculate",
];

/// Exact error returned when no LibreOffice binary is available.
pub const UNAVAILABLE_MESSAGE: &str =
    "LibreOffice (soffice) not installed; document tools unavailable";

const CONVERT_TIMEOUT: Duration = Duration::from_secs(120);
const EXTRACT_TIMEOUT: Duration = Duration::from_secs(60);

/// Locate `soffice` or `libreoffice` on PATH.
pub fn libreoffice() -> Option<PathBuf> {
    which("soffice").or_else(|| which("libreoffice"))
}

/// Lowercase extension (no dot) of `path`, `None` when absent/empty.
pub fn output_ext(path: &Path) -> Option<String> {
    let ext = path.extension().and_then(|e| e.to_str())?.to_lowercase();
    if ext.is_empty() {
        None
    } else {
        Some(ext)
    }
}

fn tail_text(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        s.chars().skip(count - max_chars).collect()
    }
}

fn uuid8() -> String {
    let u = uuid::Uuid::new_v4().simple().to_string();
    u.get(..8).unwrap_or(&u).to_string()
}

fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

async fn run_command(
    bin: &Path,
    args: &[OsString],
    timeout: Duration,
) -> Result<std::process::Output, String> {
    let mut cmd = tokio::process::Command::new(bin);
    cmd.args(args).kill_on_drop(true);
    match tokio::time::timeout(timeout, cmd.output()).await {
        Ok(Ok(out)) => Ok(out),
        Ok(Err(e)) => Err(format!("run {}: {e}", bin.display())),
        Err(_) => Err(format!(
            "{} timed out after {}s",
            bin.display(),
            timeout.as_secs()
        )),
    }
}

/// Convert `input` to `output` (format taken from output's extension) via
/// headless LibreOffice. LibreOffice names its product after the input
/// stem, so a produced file with a differing stem is moved onto `output`.
pub async fn document_convert(input: &Path, output: &Path) -> Result<String, String> {
    let Some(bin) = libreoffice() else {
        return Err(UNAVAILABLE_MESSAGE.to_string());
    };
    if !input.is_file() {
        return Err(format!("input not found: {}", input.display()));
    }
    let Some(ext) = output_ext(output) else {
        return Err(format!(
            "output path has no extension: {}",
            output.display()
        ));
    };
    let input_abs = absolute_path(input);
    let output_abs = absolute_path(output);
    let outdir = output_abs
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&outdir)
        .map_err(|e| format!("create output dir {}: {e}", outdir.display()))?;

    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("document");
    let direct_produced = outdir.join(format!("{stem}.{ext}"));
    // If LibreOffice's product (named after the input stem) would land on
    // the input itself — same output dir + same format, incl. in-place
    // recalculation — convert into a temp workdir instead so the input is
    // never deleted or clobbered before it is converted.
    let collides_with_input = direct_produced == input_abs;
    let work_outdir = if collides_with_input {
        let dir = outdir.join(format!(".agent0-convert-{}", uuid8()));
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("create conversion work dir {}: {e}", dir.display()))?;
        dir
    } else {
        outdir.clone()
    };
    let produced = work_outdir.join(format!("{stem}.{ext}"));
    if !collides_with_input {
        // Clear stale products so success below is never a pre-existing file.
        let _ = std::fs::remove_file(&produced);
        if output_abs != produced {
            let _ = std::fs::remove_file(&output_abs);
        }
    }

    let args: Vec<OsString> = vec![
        OsString::from("--headless"),
        OsString::from("--convert-to"),
        OsString::from(&ext),
        OsString::from("--outdir"),
        work_outdir.clone().into_os_string(),
        input_abs.into_os_string(),
    ];
    let proc_out = match run_command(&bin, &args, CONVERT_TIMEOUT).await {
        Ok(out) => out,
        Err(e) => {
            if collides_with_input {
                let _ = std::fs::remove_dir_all(&work_outdir);
            }
            return Err(e);
        }
    };
    let stdout = String::from_utf8_lossy(&proc_out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&proc_out.stderr).into_owned();
    let combined = format!("{stdout}{stderr}");
    let combined = combined.trim();
    let converted_msg = |bytes: u64| {
        format!(
            "converted {} -> {} ({bytes} bytes)",
            input.display(),
            output.display()
        )
    };

    if !proc_out.status.success() {
        if collides_with_input {
            let _ = std::fs::remove_dir_all(&work_outdir);
        }
        return Err(format!(
            "LibreOffice conversion failed for {} -> {} (exit {}): {}",
            input.display(),
            output.display(),
            proc_out.status,
            tail_text(combined, 2000)
        ));
    }
    if produced.exists() && produced == output_abs {
        let bytes = std::fs::metadata(&output_abs).map(|m| m.len()).unwrap_or(0);
        return Ok(converted_msg(bytes));
    }
    if produced.exists() {
        let placed = match std::fs::rename(&produced, &output_abs) {
            Ok(()) => Ok(()),
            Err(_) => match std::fs::copy(&produced, &output_abs) {
                Ok(_) => std::fs::remove_file(&produced),
                Err(e) => Err(e),
            },
        };
        return match placed {
            Ok(()) => {
                if collides_with_input {
                    let _ = std::fs::remove_dir_all(&work_outdir);
                }
                let bytes = std::fs::metadata(&output_abs).map(|m| m.len()).unwrap_or(0);
                Ok(converted_msg(bytes))
            }
            Err(e) => Err(format!(
                "LibreOffice produced {} but it could not be placed at {}: {e}",
                produced.display(),
                output.display()
            )),
        };
    }
    if !collides_with_input && output_abs.exists() {
        let bytes = std::fs::metadata(&output_abs).map(|m| m.len()).unwrap_or(0);
        return Ok(converted_msg(bytes));
    }
    if collides_with_input {
        let _ = std::fs::remove_dir_all(&work_outdir);
    }
    Err(format!(
        "LibreOffice did not produce {} (exit {}): {}",
        output.display(),
        proc_out.status,
        tail_text(combined, 2000)
    ))
}

fn unique_document_stem(input: &Path) -> String {
    let raw = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("document");
    let mapped: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        .collect();
    let trimmed = mapped.trim_matches('.');
    let stem = if trimmed.is_empty() {
        "document"
    } else {
        trimmed
    };
    let capped: String = stem.chars().take(60).collect();
    format!("{capped}-{}", uuid8())
}

async fn extract_pdf_text(pdf: &Path) -> Result<String, String> {
    if let Some(pdftotext) = which("pdftotext") {
        let args: Vec<OsString> = vec![
            OsString::from("-layout"),
            pdf.as_os_str().to_os_string(),
            OsString::from("-"),
        ];
        let out = run_command(&pdftotext, &args, EXTRACT_TIMEOUT).await?;
        if !out.status.success() {
            let detail = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return Err(format!(
                "pdftotext failed on {} (exit {}): {}",
                pdf.display(),
                out.status,
                tail_text(detail.trim(), 2000)
            ));
        }
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        if text.trim().is_empty() {
            return Err(format!("pdftotext produced no text from {}", pdf.display()));
        }
        return Ok(text);
    }
    if let Some(strings_bin) = which("strings") {
        let args: Vec<OsString> = vec![pdf.as_os_str().to_os_string()];
        let out = run_command(&strings_bin, &args, EXTRACT_TIMEOUT).await?;
        if !out.status.success() {
            let detail = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return Err(format!(
                "strings fallback failed on {} (exit {}); converted PDF retained at {}: {}",
                pdf.display(),
                out.status,
                pdf.display(),
                tail_text(detail.trim(), 2000)
            ));
        }
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        if !text.trim().is_empty() {
            return Ok(format!(
                "[pdftotext unavailable; strings fallback from {}]\n{}",
                pdf.display(),
                truncate(&text, 50_000)
            ));
        }
    }
    Err(format!(
        "pdftotext not available to extract text; converted PDF retained at {} (install poppler-utils pdftotext)",
        pdf.display()
    ))
}

/// Convert `input` to a PDF under `state_dir()/documents/` and extract its
/// text (pdftotext if present, else a strings fallback / PDF-path error).
pub async fn document_render(input: &Path) -> Result<String, String> {
    if libreoffice().is_none() {
        return Err(UNAVAILABLE_MESSAGE.to_string());
    }
    if !input.is_file() {
        return Err(format!("input not found: {}", input.display()));
    }
    let dir = state_dir().join("documents");
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("create documents dir {}: {e}", dir.display()))?;
    let pdf = dir.join(format!("{}.pdf", unique_document_stem(input)));
    document_convert(input, &pdf).await?;
    extract_pdf_text(&pdf).await
}

/// Recalculate a document by converting it to the same format (output's
/// extension, e.g. xlsx -> xlsx) via headless LibreOffice.
pub async fn document_recalculate(input: &Path, output: &Path) -> Result<String, String> {
    let text = document_convert(input, output).await?;
    let ext = output_ext(output).unwrap_or_else(|| "same".to_string());
    Ok(format!(
        "{text}\nnote: recalculated via LibreOffice headless conversion to {ext} (same-format conversion; formulas are recalculated on load)."
    ))
}

// ---------------- Tools ----------------

fn reason_prop() -> Value {
    json!({"type":"string","description":"REQUIRED non-empty: brief decision rationale for this call, or \"nan\"/\"none\" to explicitly acknowledge a trivial/routine action. Empty/missing reason is rejected."})
}

fn exec_tool(
    name: &str,
    description: &str,
    mut props: serde_json::Map<String, Value>,
    required: &[&str],
) -> ToolDef {
    props.insert("reason".to_string(), reason_prop());
    let mut req: Vec<Value> = required.iter().map(|r| json!(r)).collect();
    req.push(json!("reason"));
    ToolDef {
        name: name.into(),
        description: description.into(),
        parameters: json!({"type":"object","properties":props,"required":req,"additionalProperties":false}),
    }
}

fn props_of(pairs: &[(&str, &str)]) -> serde_json::Map<String, Value> {
    pairs
        .iter()
        .map(|(k, d)| ((*k).to_string(), json!({"type":"string","description": *d})))
        .collect()
}

pub fn tool_definitions() -> Vec<ToolDef> {
    vec![
        exec_tool(
            "document_convert",
            "Convert a document/spreadsheet/presentation via headless LibreOffice (soffice). Output extension selects the target format (e.g. .pdf, .xlsx, .csv, .docx).",
            props_of(&[
                ("input", "Input file path (relative to cwd)"),
                ("output", "Output file path; extension selects format"),
            ]),
            &["input", "output"],
        ),
        exec_tool(
            "document_render",
            "Render a document to text: converts to PDF under state/documents via LibreOffice, then extracts text with pdftotext if available (otherwise a strings fallback, or an error naming the retained PDF path).",
            props_of(&[("input", "Input file path (relative to cwd)")]),
            &["input"],
        ),
        exec_tool(
            "document_recalculate",
            "Recalculate a spreadsheet/document by converting it to the same format via headless LibreOffice (e.g. xlsx -> xlsx); keep the output extension the same as the input.",
            props_of(&[
                ("input", "Input file path (relative to cwd)"),
                ("output", "Output file path with the same extension as input"),
            ]),
            &["input", "output"],
        ),
    ]
}

fn arg_str(args: &Value, k: &str) -> String {
    args.get(k)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn resolve_path(cwd: &Path, p: &str) -> PathBuf {
    let path = Path::new(p);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

pub async fn execute(runner: &Runner, call: &ToolCall) -> Option<String> {
    let cwd = runner.cwd.clone();
    match call.name.as_str() {
        "document_convert" => {
            let input = arg_str(&call.arguments, "input");
            let output = arg_str(&call.arguments, "output");
            if input.trim().is_empty() || output.trim().is_empty() {
                return Some(
                    "ERROR: document_convert requires `input` and `output` paths".to_string(),
                );
            }
            let input_path = resolve_path(&cwd, &input);
            let output_path = resolve_path(&cwd, &output);
            match document_convert(&input_path, &output_path).await {
                Ok(s) => Some(s),
                Err(e) => Some(format!("ERROR: {e}")),
            }
        }
        "document_render" => {
            let input = arg_str(&call.arguments, "input");
            if input.trim().is_empty() {
                return Some("ERROR: document_render requires `input` path".to_string());
            }
            let input_path = resolve_path(&cwd, &input);
            match document_render(&input_path).await {
                Ok(s) => Some(format!("rendered {}\n\n{s}", input_path.display())),
                Err(e) => Some(format!("ERROR: {e}")),
            }
        }
        "document_recalculate" => {
            let input = arg_str(&call.arguments, "input");
            let output = arg_str(&call.arguments, "output");
            if input.trim().is_empty() || output.trim().is_empty() {
                return Some(
                    "ERROR: document_recalculate requires `input` and `output` paths".to_string(),
                );
            }
            let input_path = resolve_path(&cwd, &input);
            let output_path = resolve_path(&cwd, &output);
            match document_recalculate(&input_path, &output_path).await {
                Ok(s) => Some(s),
                Err(e) => Some(format!("ERROR: {e}")),
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_ext_mapping() {
        assert_eq!(output_ext(Path::new("a/B.XLSX")), Some("xlsx".to_string()));
        assert_eq!(output_ext(Path::new("doc.PDF")), Some("pdf".to_string()));
        assert_eq!(
            output_ext(Path::new("archive.tar.gz")),
            Some("gz".to_string())
        );
        assert_eq!(output_ext(Path::new("noext")), None);
        assert_eq!(output_ext(Path::new("trailing.")), None);
        assert_eq!(output_ext(Path::new(".hidden")), None);
    }

    #[test]
    fn unavailable_message_constant() {
        assert_eq!(
            UNAVAILABLE_MESSAGE,
            "LibreOffice (soffice) not installed; document tools unavailable"
        );
    }

    #[test]
    fn tail_text_keeps_end() {
        assert_eq!(tail_text("abcdef", 3), "def");
        assert_eq!(tail_text("abc", 10), "abc");
    }

    #[test]
    fn tool_definitions_cover_reason_tools() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, REASON_TOOLS.to_vec());
        for def in &defs {
            let req = def
                .parameters
                .get("required")
                .and_then(|r| r.as_array())
                .cloned()
                .unwrap_or_default();
            assert!(
                req.iter().any(|r| r.as_str() == Some("reason")),
                "{} schema missing required reason",
                def.name
            );
        }
    }

    #[tokio::test]
    async fn convert_reports_unavailable_when_soffice_missing() {
        // Env-dependent by design: only the unavailable branch is asserted;
        // when soffice is present we merely confirm it resolves to a file.
        match libreoffice() {
            None => {
                let err = document_convert(Path::new("missing-input.docx"), Path::new("out.pdf"))
                    .await
                    .expect_err("must fail without LibreOffice");
                assert_eq!(err, UNAVAILABLE_MESSAGE);
            }
            Some(bin) => {
                assert!(
                    bin.is_file(),
                    "libreoffice binary should exist: {}",
                    bin.display()
                );
            }
        }
    }
}
