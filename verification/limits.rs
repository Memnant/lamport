//! Minimal caller of the public search API for two synthetic Engine-mode limits.
use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages, TtftLimit};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat};
use lamport_core::model::ModelSpec;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (name, board, weight_format, prompt_tokens, target_s) = match args.next().as_deref() {
        Some("gemma") => ("gemma-3-4b", "corsair-4card", NumFormat::Mxint4, 128, 0.005),
        Some("oss") => ("gpt-oss-120b", "fractile-like", NumFormat::Bf16, 512, 0.050),
        _ => return Err("usage: limits {gemma|oss} [uncapped]".into()),
    };
    let limit = match args.next().as_deref() {
        Some("uncapped") => None,
        None => Some(TtftLimit {
            prompt_tokens,
            target_s,
            images: 0.0,
        }),
        _ => return Err("expected uncapped or end of arguments".into()),
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let spec = ModelSpec::from_hf_config_path(root.join(format!("models/{name}/config.json")))?;
    let inventory = Inventory::from_spec(&spec);
    let machine = Machine::load(root.join(format!("machines/{board}.yaml")))?.machine;
    let cm = CostModel::new(&inventory, &machine, Calib::default());
    let base = Plan {
        weight_format,
        kv_format: NumFormat::Bf16,
        ..Plan::default()
    };
    let state = State {
        contexts: vec![4096.0; 8],
        ..State::default()
    };
    let space = SplitSpace {
        groups: vec![1, 2, 4],
        stages: Stages::Rebalanced,
        ..SplitSpace::new(machine.device_count)
    };
    let result = cm.search_within(
        &base,
        &state,
        &space,
        Mode::Engine,
        true,
        DEFAULT_TIE_BAND,
        limit,
    )?;
    println!(
        "candidates={} placed={} pruned={} ties={} winner={:?}",
        result.candidates,
        result.placed,
        result.pruned,
        result.ties.len(),
        result.best.map(|p| (p.plan.tp, p.plan.pp, p.step.tpot))
    );
    Ok(())
}
