//! Differential search witness for Lamport #392. Runs locally on CPU only.
//! LAMPORT_WITNESS selects rebalanced, even, ttft or exact. For a single
//! input pass --id N. --list prints the frozen inventory for the selected set.
//! No engine launch is executed. Every float is encoded by its IEEE-754 bits.

use std::env;
use std::error::Error;
use std::io::{self, Write};
use std::path::Path;

use lamport_core::cost::placement::{Mode, Placed};
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages, TtftLimit};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::engine::{Engine, EngineLaunch, LaunchOptions};
use lamport_core::machine::{Machine, NumFormat, TopologyLevel};
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::plan::{PlanIr, Provenance, Workload};
use lamport_core::profile::EngineTarget;
use lamport_core::units::{BytesPerS, Nanos};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

type Check<T> = Result<T, Box<dyn Error>>;

// Frozen public manifest: repository models/*/config.json and machines/*.yaml,
// sorted by name. This protects ids from changes in directory enumeration order.
const MODELS: [&str; 44] = [
    "deepseek-v3",
    "deepseek-v3.2",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "gemma-2-27b",
    "gemma-2-9b",
    "gemma-3-1b",
    "gemma-3-27b",
    "gemma-3-4b",
    "gemma-4-12b",
    "gemma-4-26b-a4b",
    "gemma-4-31b",
    "glm-4.5",
    "glm-4.5-air",
    "glm-4.7",
    "glm-4.7-flash",
    "gpt-oss-120b",
    "gpt-oss-20b",
    "granite-3.1-8b-instruct",
    "kimi-k2",
    "kimi-linear-48b-a3b-instruct",
    "llama-3.1-405b",
    "llama-3.1-70b",
    "llama-3.1-8b",
    "llama-3.2-1b",
    "llama-3.2-3b",
    "llama-4-maverick",
    "llama-4-scout",
    "mistral-7b-v0.1",
    "nemotron-3-nano-30b-a3b",
    "nemotron-nano-9b-v2",
    "qwen2-57b-a14b-instruct",
    "qwen3-0.6b-base",
    "qwen3-235b-a22b",
    "qwen3-30b-a3b",
    "qwen3-32b",
    "qwen3-next-80b-a3b",
    "qwen3.5-27b",
    "qwen3.5-35b-a3b",
    "qwen3.5-397b-a17b",
    "qwen3.5-4b",
    "qwen3.6-27b",
    "qwen3.6-35b-a3b",
    "smollm3-3b",
];
const MACHINES: [&str; 38] = [
    "a100x8-nvlink",
    "arc-pro-b60-1",
    "b200x8-nvlink",
    "corsair-1card",
    "corsair-2card-bridged",
    "corsair-4card",
    "fractile-like",
    "furiosa-rngd8",
    "gaudi3x8-roce",
    "gb200-nvl72",
    "gh200",
    "gh200x8-nvlink",
    "groqrack-64",
    "h100-host",
    "h100x8-nvlink",
    "h100x8-pcie",
    "h200x8-nvlink",
    "l40sx8-pcie",
    "m4-pro-20-bf16",
    "mi300x8-xgmi",
    "mi325x8-xgmi",
    "mi355x8-xgmi",
    "rebel100x8",
    "rtx3090-bf16-1",
    "rtx4060-1",
    "rtx4060-laptop-1",
    "rtx4060ti-16g-1",
    "rtx4090x4",
    "rtx5060-laptop-bf16-1",
    "rtx5060ti-16g-1",
    "rtx5070ti-laptop-1",
    "sn40l-16",
    "sn40l-8",
    "t4-fp16-1",
    "tenstorrent-p150x4",
    "tenstorrent-p300x2",
    "tpu-v6e-1",
    "tpu-v6e-8",
];

#[derive(Clone, Copy)]
struct Recipe {
    suite: &'static str,
    label: &'static str,
    model: &'static str,
    machine: &'static str,
    nodes: u32,
    batch: u32,
    weights: Option<NumFormat>,
}

#[derive(Clone, Copy)]
struct Job {
    id: usize,
    r: Recipe,
    mode: Mode,
}

impl Job {
    fn header(self) -> Value {
        let r = self.r;
        let mode = match self.mode {
            Mode::Hal => "Hal",
            Mode::Engine => "Engine",
        };
        json!({
            "id": self.id,
            "key": format!("{}:{}:{}:{}:{mode}", r.suite, r.label, r.model, r.machine),
            "suite": r.suite,
            "model": r.model,
            "machine": r.machine,
            "mode": mode,
            "scenario": r.label,
            "batch": r.batch,
            "nodes": r.nodes,
            "upstream_bench": r.suite == "bench" && self.mode == Mode::Hal && variant()=="rebalanced",
            "variant": variant(),
        })
    }
}

fn variant() -> &'static str {
    match env::var("LAMPORT_WITNESS").as_deref() {
        Ok("even") => "even",
        Ok("rebalanced") => "rebalanced",
        Ok("ttft") => "ttft",
        Ok("exact") => "exact",
        _ => panic!("expected LAMPORT_WITNESS=rebalanced|even|ttft|exact"),
    }
}

fn jobs() -> Vec<Job> {
    let mut out = Vec::new();
    let mut pair = |r: Recipe| {
        for mode in [Mode::Hal, Mode::Engine] {
            out.push(Job {
                id: out.len(),
                r,
                mode,
            });
        }
    };
    if variant() == "exact" {
        for model in [
            "qwen3-0.6b-base",
            "llama-3.2-1b",
            "smollm3-3b",
            "llama-3.1-8b",
            "mistral-7b-v0.1",
            "qwen3-30b-a3b",
        ] {
            for machine in [
                "corsair-2card-bridged",
                "corsair-4card",
                "h100x8-nvlink",
                "sn40l-8",
            ] {
                pair(Recipe {
                    suite: "matrix",
                    label: "stock",
                    model,
                    machine,
                    nodes: 1,
                    batch: 8,
                    weights: None,
                });
            }
        }
        pair(Recipe {
            suite: "stress",
            label: "middle-stages",
            model: "llama-3.2-1b",
            machine: "corsair-4card",
            nodes: 1,
            batch: 8,
            weights: None,
        });
        return out;
    }
    for (label, model, machine, nodes, batch, weights) in [
        (
            "dense-405b-h100x64",
            "llama-3.1-405b",
            "h100x8-nvlink",
            8,
            64,
            NumFormat::Bf16,
        ),
        (
            "dense-405b-sn40l-64",
            "llama-3.1-405b",
            "sn40l-16",
            4,
            64,
            NumFormat::Bf16,
        ),
        (
            "moe-1t-h100x1024",
            "kimi-k2",
            "h100x8-nvlink",
            128,
            256,
            NumFormat::Fp8,
        ),
    ] {
        pair(Recipe {
            suite: "bench",
            label,
            model,
            machine,
            nodes,
            batch,
            weights: Some(weights),
        });
    }
    for model in MODELS {
        for machine in MACHINES {
            pair(Recipe {
                suite: "matrix",
                label: "stock",
                model,
                machine,
                nodes: 1,
                batch: 8,
                weights: None,
            });
        }
    }
    // Additional cells intentionally separate from both the shipped matrix and the bench.
    for (label, model, machine, batch) in [
        ("zero-band", "llama-3.1-70b", "h100x8-nvlink", 8),
        ("mixed-lengths", "llama-3.1-8b", "corsair-2card-bridged", 12),
        ("no-prune", "qwen3-0.6b-base", "h100x8-pcie", 16),
        ("wide-band", "qwen3-30b-a3b", "h100x8-nvlink", 64),
        ("engine-filters", "gpt-oss-20b", "h100x8-nvlink", 8),
        ("expert-replicas", "qwen3-30b-a3b", "h100x8-nvlink", 12),
        ("long-kv", "llama-3.1-8b", "h100-host", 32),
    ] {
        pair(Recipe {
            suite: "stress",
            label,
            model,
            machine,
            nodes: 1,
            batch,
            weights: None,
        });
    }
    out
}

fn selection() -> Check<(Option<usize>, bool)> {
    let mut args = env::args().skip(1);
    let selected = match args.next().as_deref() {
        Some("--list") => (None, true),
        Some("--id") => (Some(args.next().ok_or("missing id")?.parse()?), false),
        _ => return Err("expected --list or --id N".into()),
    };
    if args.next().is_some() {
        return Err("unexpected arguments".into());
    }
    Ok(selected)
}

// serde_json::to_value retains finite f64 values directly, without parsing text.
// Verify that the typed value round-trips before encoding the bits. In particular,
// do not let a non-finite number silently masquerade as JSON null.
fn checked<T: Serialize + DeserializeOwned + PartialEq>(data: &T) -> Check<Value> {
    let encoded = serde_json::to_value(data)?;
    if &serde_json::from_value::<T>(encoded.clone())? != data {
        return Err("non-roundtripping typed result (possible non-finite float)".into());
    }
    Ok(encoded)
}

fn encode_bits(value: &mut Value) {
    match value {
        Value::Number(n) if n.is_f64() => {
            let bits = n.as_f64().expect("f64 number").to_bits();
            *value = Value::String(format!("f64:{bits:016x}"));
        }
        Value::Array(items) => items.iter_mut().for_each(encode_bits),
        Value::Object(dict) => dict.values_mut().for_each(encode_bits),
        _ => {}
    }
}

fn formats(job: Job, machine: &Machine) -> Check<(NumFormat, NumFormat)> {
    use NumFormat::{Bf16, Fp8, Fp16, Mxint4, Mxint8};
    if let Some(weight) = job.r.weights {
        return Ok((weight, Bf16));
    }
    // The matrix is a synthetic workload, not a claim about the checkpoint's native dtype.
    // Use BF16 except where the machine only offers other compute rates.
    let rates = &machine.device.compute.peak_flops_per_s;
    let weight = [Bf16, Fp16, Mxint4, Mxint8, Fp8]
        .into_iter()
        .find(|fmt| rates.contains_key(fmt))
        .ok_or("machine has no matrix weight format")?;
    let kv = if job.r.label == "mixed-lengths" {
        Fp8
    } else if job.r.machine == "groqrack-64" {
        Fp16
    } else {
        Bf16
    };
    Ok((weight, kv))
}

// The unmodified Plan includes the raw class defaults, overrides, stage_layers
// and sparse per-layer map. IR records the effective placement as [start,end)
// runs. layer_group_by_index also maps each layer explicitly to its IR run,
// including layers that needed no override. StepResult includes all layer costs.
fn placed(
    p: &Placed,
    cm: &CostModel<'_>,
    provenance: &Provenance,
    targets: &[EngineTarget],
) -> Check<Value> {
    let mut ir = PlanIr::build(cm, &p.plan, &p.step, provenance.clone())?;
    let mut launches = serde_json::Map::new();
    for target in targets {
        let name = target.engine.key().to_owned();
        ir.targets.insert(name.clone(), target.verdict(&p.plan));
        // Static construction only. A refusal is useful output; it must not filter
        // the search post hoc or be interpreted as an engine that actually ran.
        let launch = match EngineLaunch::build(cm, &p.plan, &ir, target, &LaunchOptions::default())
        {
            Ok(settings) => checked(&settings)?,
            Err(error) => return Err(format!("launch construction for {name}: {error}").into()),
        };
        launches.insert(name, launch);
    }

    let mut indices = Vec::with_capacity(cm.model.layers.len());
    for (i, run) in ir.placement.iter().enumerate() {
        for layer in run.layers.start..run.layers.end {
            let actual = cm
                .model
                .layers
                .get(indices.len())
                .ok_or("IR has extra layers")?;
            if actual.index != layer || cm.layer_placement(actual, &p.plan) != run.classes {
                return Err(format!("incorrect placement run for layer {layer}").into());
            }
            indices.push((layer, i));
        }
    }
    if indices.len() != cm.model.layers.len() {
        return Err("IR omits decoder layers".into());
    }
    let mut answer = json!({
        "objective_s": checked(&p.objective_s)?,
        "tpot_bits": format!("{:016x}",p.step.tpot.to_bits()),
        "layer_group_by_index": indices,
    });
    answer["plan"] = checked(&p.plan)?;
    answer["step"] = checked(&p.step)?;
    answer["ir"] = checked(&ir)?;
    answer["launch"] = Value::Object(launches);
    Ok(answer)
}

fn run(job: Job) -> Check<Value> {
    let r = job.r;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("models").join(r.model).join("config.json");
    let spec = ModelSpec::from_hf_config_path(&path)?;
    let facts = CheckpointFacts::from_hf_config_path(&path)?;
    let inventory = Inventory::from_spec(&spec);
    let targets = [
        EngineTarget::new(Engine::Vllm, &spec, facts.clone()),
        EngineTarget::new(Engine::Sglang, &spec, facts),
    ];
    let loaded = Machine::load(root.join("machines").join(format!("{}.yaml", r.machine)))?;
    let mut machine = loaded.machine;
    if r.nodes > 1 {
        // Exactly the synthetic extra level in benches/search.rs.
        machine.topology.push(TopologyLevel {
            level: "cluster".into(),
            devices: r.nodes,
            bytes_per_s: BytesPerS(50e9),
            hop_ns: Nanos(5000.0),
            shared: false,
            link_bytes_per_s: None,
            source: None,
        });
        machine.device_count *= r.nodes;
    }
    let (weight_format, kv_format) = formats(job, &machine)?;
    let base = Plan {
        weight_format,
        kv_format,
        ..Plan::default()
    };
    let mut state = State {
        contexts: vec![4096.0; r.batch as usize],
        ..State::default()
    };
    let mut space = SplitSpace {
        groups: vec![1, 2, 4],
        stages: Stages::Rebalanced,
        ..SplitSpace::new(machine.device_count)
    };
    let mut prune = true;
    let mut band = DEFAULT_TIE_BAND;
    match r.label {
        "zero-band" => band = 0.0,
        "no-prune" => prune = false,
        "wide-band" => band = 1.0,
        "mixed-lengths" => {
            state.contexts = [127.0, 1024.0, 4097.0, 8192.0].repeat(3);
            space.groups = vec![1, 2, 3, 4];
        }
        "engine-filters" => space.targets = targets.to_vec(),
        "expert-replicas" => {
            space.groups = vec![1, 2, 3, 4];
            space.redundant_per_rank = vec![0, 1, 2];
        }
        "long-kv" => state.contexts.fill(32768.0),
        _ => {}
    }
    // Rotate through four synthetic ceilings, pairing HAL and Engine by id.
    let (prompt_tokens, target_s) =
        [(128, 0.005), (512, 0.05), (2048, 1.0), (8192, 4.0)][(job.id / 2) % 4];
    let ttft = match variant() {
        "rebalanced" => None,
        "even" => {
            space.stages = Stages::Even;
            None
        }
        "ttft" => Some(TtftLimit {
            prompt_tokens,
            images: 0.0,
            target_s,
        }),
        "exact" => {
            space.stages = Stages::Exact;
            if r.label == "middle-stages" {
                // Keep eligible four-stage plans visible even if TP4 wins.
                space.allow_dp = false;
                space.groups = vec![4];
                space.max_pp = Some(4);
                band = 1000.0;
            } else {
                space.max_pp = Some(2);
            }
            // Disable outer pruning. The partition solver retains its own bounds.
            prune = false;
            None
        }
        _ => unreachable!(),
    };
    let provenance = Provenance {
        lamport_version: lamport_core::VERSION.to_owned(),
        machine: r.machine.to_owned(),
        machine_sha256: loaded.sha256,
        model: r.model.to_owned(),
        config_sha256: spec.source.config_sha256.clone(),
        calibration: "uncalibrated".into(),
        engine: None,
        workload: Workload {
            concurrency: r.batch,
            mean_context: state.contexts.iter().sum::<f64>() / f64::from(r.batch),
            tpot_target_s: None,
            file_sha256: None,
        },
        split_space: Some(format!(
            "{} devices; {:?}; G={:?}",
            space.devices, space.stages, space.groups
        )),
        bound: None,
    };
    let cm = CostModel::new(&inventory, &machine, Calib::default());
    let mut answer = job.header();
    answer["input"] = json!({
        "devices": space.devices,
        "max_pp": space.max_pp,
        "allow_dp": space.allow_dp,
        "allow_ep": space.allow_ep,
        "groups": space.groups,
        "redundant_per_rank": space.redundant_per_rank,
        "stages": format!("{:?}", space.stages),
        "ttft": ttft.map(|v| (v.prompt_tokens, v.images, v.target_s)),
        "prune": prune,
        "tie_band": band,
        "targets": space.targets.iter().map(EngineTarget::profile_id).collect::<Vec<_>>(),
        "base": base,
        "state": state,
        "calibration": cm.calib,
        "provenance": provenance,
    });
    let result = cm
        .search_within(&base, &state, &space, job.mode, prune, band, ttft)
        .map_err(|problem| format!("search_within: {problem:?}"))?;
    answer["status"] = json!(if result.best.is_some() {
        "ok"
    } else {
        "infeasible"
    });
    answer["stats"] = json!({
        "candidates": result.candidates,
        "placed": result.placed,
        "pruned": result.pruned,
        "ties": result.ties.len(),
    });
    answer["best"] = match &result.best {
        None => Value::Null,
        Some(best) => placed(best, &cm, &provenance, &targets)?,
    };
    // Preserve the returned order, even for identical TPOT values.
    let ties = result
        .ties
        .iter()
        .map(|tie| placed(tie, &cm, &provenance, &targets))
        .collect::<Check<Vec<_>>>()?;
    answer["ties"] = Value::Array(ties);
    // Do not filter or reorder results. Measure the corresponding unlimited
    // winner as well as all limited plans. Fail closed on a non-finite result.
    let measure = |p: &Placed| -> Check<f64> {
        let t = lamport_core::analysis::unloaded_ttft(
            &cm,
            &p.plan,
            prompt_tokens,
            0.0,
            job.mode == Mode::Hal,
        )?;
        if !t.is_finite() || t < 0.0 || ttft.is_some_and(|l| t > l.target_s) {
            return Err("invalid or over-limit TTFT".into());
        }
        Ok(t)
    };
    if matches!(variant(), "ttft" | "rebalanced") {
        let mut times = Vec::new();
        if let Some(best) = &result.best {
            times.push(measure(best)?);
        }
        if ttft.is_some() {
            for tie in &result.ties {
                times.push(measure(tie)?);
            }
        }
        answer["observed_ttft_s"] = json!(times);
    }
    Ok(answer)
}

fn failure(job: Job, status: &str, reason: &str) -> Value {
    let mut out = job.header();
    out["status"] = json!(status);
    out["error"] = json!(reason);
    out
}

fn main() -> Check<()> {
    let (id, list) = selection()?;
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    let mut failed = 0;
    let mut count = 0;
    for job in jobs().into_iter().filter(|j| id.is_none_or(|n| n == j.id)) {
        let mut line = if list {
            job.header()
        } else {
            eprintln!(
                "start id={} {} {} {:?}",
                job.id, job.r.model, job.r.machine, job.mode
            );
            match std::panic::catch_unwind(|| run(job)) {
                Ok(Ok(answer)) => answer,
                Ok(Err(error)) => {
                    failed += 1;
                    failure(job, "error", &error.to_string())
                }
                Err(_) => {
                    failed += 1;
                    failure(job, "panic", "see stderr")
                }
            }
        };
        encode_bits(&mut line);
        serde_json::to_writer(&mut stdout, &line)?;
        stdout.write_all(b"\n")?;
        stdout.flush()?;
        count += 1;
    }
    eprintln!("completed={count} failed={failed}");
    if count == 0 {
        return Err("no cases selected; check id and shard".into());
    }
    if failed > 0 {
        return Err("errors or panics are not evidence of equivalence".into());
    }
    Ok(())
}
