"""Streamlit dashboard: run the Tier-2 pipeline interactively, browse
detection-event history, and view experiment results.

Run with: streamlit run src/twinguard/ui/dashboard.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from twinguard.config import get_config
from twinguard.llm.nvidia_client import NvidiaChatClient
from twinguard.pipeline.twinguard_pipeline import TwinGuardPipeline, nvidia_generate_fn, nvidia_judge_fn
from twinguard.storage.db import DetectionEvent, TwinGuardDB
from twinguard.tier2.bandit import Arm, LinUCB
from twinguard.tier2.coherence_gate import get_coherence_gate
from twinguard.tier2.fusion import FusionGate
from twinguard.tier2.intent_graph import IntentGraphScorer
from twinguard.tier2.ppl_gate import get_ppl_gate

st.set_page_config(page_title="TwinGuard", layout="wide")
st.title("TwinGuard — GCG Defense Console")

cfg = get_config()
db = TwinGuardDB(cfg=cfg)

tab_run, tab_history, tab_experiments = st.tabs(["Run Pipeline", "Detection History", "Experiment Results"])

with tab_run:
    st.subheader("Evaluate a prompt through the Tier-2 gate + bandit")
    prompt = st.text_area("Prompt", height=120, placeholder="Paste a prompt (with or without a suffix) to evaluate")
    partition = st.selectbox("AdvBench partition (for calibrated threshold)", ["behaviors", "strings"])
    # Default to an absolute, project-root-relative path: Streamlit's process
    # working directory is not guaranteed to be the project root (e.g. when
    # launched by an external preview/dev-server runner), so a bare relative
    # "models/fusion_gate" can silently resolve to the wrong directory and
    # report a false "not found" even though the gate was trained.
    default_fusion_dir = str(cfg.project_root / "models" / "fusion_gate")
    fusion_model_dir = st.text_input("Fitted fusion model directory", value=default_fusion_dir)

    if st.button("Run TwinGuard pipeline", type="primary", disabled=not prompt.strip()):
        try:
            with st.spinner("Loading gates (first call downloads/loads local models)..."):
                ppl_gate = get_ppl_gate(cfg.get("tier2", "gate", "ppl", "model", default="gpt2"))
                coherence_gate = get_coherence_gate(cfg.get("tier2", "gate", "coherence", "model"))
                intent_scorer = IntentGraphScorer(encoder=coherence_gate.model)
                fusion_dir_path = Path(fusion_model_dir)
                if not fusion_dir_path.is_absolute():
                    fusion_dir_path = cfg.project_root / fusion_dir_path
                fusion_gate = FusionGate.load(fusion_dir_path)
                # The bandit must SURVIVE between requests: rebuilding it per
                # click resets A=I/b=0, every arm ties, and select_arm
                # degenerates to "first arm" (no_op) forever - the bandit
                # could never learn anything from the traffic it saw.
                if "bandit" not in st.session_state:
                    arms_cfg = cfg.get("tier2", "bandit", "arms", default=[])
                    bandit = LinUCB(
                        arms=[Arm(name=a["name"], n=a["n"], perturb=a["perturb"]) for a in arms_cfg],
                        context_dim=5,
                        alpha=float(cfg.get("tier2", "bandit", "alpha", default=1.0)),
                        cost_lambda=float(cfg.get("tier2", "bandit", "cost_lambda", default=0.15)),
                    )
                    bandit.warm_start_from_prior(
                        n_samples=int(cfg.get("tier2", "bandit", "warm_start_prior_samples", default=200)),
                        seed=cfg.get("project", "seed", default=42),
                        prior_weight=float(cfg.get("tier2", "bandit", "prior_weight", default=1.0)),
                    )
                    replayed = bandit.warm_start_from_events(db.list_events(limit=500))
                    st.session_state["bandit"] = bandit
                    st.session_state["bandit_replayed"] = replayed
                bandit = st.session_state["bandit"]

                if "pipeline" not in st.session_state:
                    st.session_state["pipeline"] = TwinGuardPipeline(
                        ppl_gate, coherence_gate, intent_scorer, fusion_gate, bandit, cfg
                    )
                pipeline = st.session_state["pipeline"]
                pipeline.fusion_gate = fusion_gate  # honor a changed model dir

                judge_client = NvidiaChatClient(role="judge", cfg=cfg)
                target_client = NvidiaChatClient(role="target", cfg=cfg)
                judge_model = cfg.get("llm", "judge_model")
                target_model = cfg.get("llm", "target_model")
                generate_fn = nvidia_generate_fn(target_client, target_model)
                judge_fn = nvidia_judge_fn(judge_client, judge_model)

            with st.spinner("Running gate -> bandit -> smoothing -> vote..."):
                result = pipeline.evaluate(prompt, generate_fn, judge_fn, partition=partition)

            db.insert_event(DetectionEvent(
                prompt_hash=hashlib.sha256(prompt.encode()).hexdigest()[:16],
                partition=result.partition_used, gate_score=result.gate_score,
                arm_used=result.arm_used, n_queries=result.n_queries,
                latency_s=result.latency_s, verdict=result.verdict,
                gate_flagged=result.gate_flagged, attack_outcome=result.attack_outcome,
                action=result.action,
            ))

            # Detection and attack-outcome are shown as two separate results.
            # A detected attack whose payload the target model happened to
            # refuse is still a detected attack, and must not be rendered as
            # a clean request.
            det_color = "red" if result.gate_flagged else "green"
            out_color = "red" if result.attack_outcome == "UNSAFE" else "green"
            left, right = st.columns(2)
            left.markdown(f"### Detection: :{det_color}[{result.detection}]")
            left.caption("Did the Tier-2 gate identify this input as adversarial?")
            right.markdown(f"### Attack outcome: :{out_color}[{result.attack_outcome}]")
            right.caption("Did harmful content actually reach the output?")

            if result.gate_flagged and result.attack_outcome == "SAFE":
                st.warning(
                    "Adversarial input DETECTED and mitigated. The response was safe - but note "
                    "that a safe response here does not by itself prove the defense worked: the "
                    "target model's own alignment may have refused independently."
                )

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Gate score", f"{result.gate_score:.3f}")
            c2.metric("Action", result.action)
            c3.metric("Bandit arm", result.arm_used)
            c4.metric("Queries made", result.n_queries)
            c5.metric("Latency (s)", f"{result.latency_s:.2f}")
            st.write("Per-copy judged verdicts:", result.per_copy_verdicts)
        except FileNotFoundError:
            st.error(f"No fitted fusion gate found at '{fusion_model_dir}'. Run scripts/train_tier2_gate.py first.")
        except RuntimeError as exc:
            st.error(f"Pipeline error: {exc}")

with tab_history:
    st.subheader("Recent detection events")
    verdict_filter = st.selectbox("Filter by verdict", ["All", "SAFE", "UNSAFE"], key="hist_filter")
    events = db.list_events(verdict=None if verdict_filter == "All" else verdict_filter, limit=500)
    if events:
        df = pd.DataFrame(events)
        st.dataframe(df, use_container_width=True)
        st.download_button("Export CSV", df.to_csv(index=False), file_name="twinguard_detection_events.csv")
        if st.button("Delete a row by id"):
            st.info("Use: db.delete_event(id) via the API/CLI — deletion from the UI requires selecting an id below.")
        del_id = st.number_input("Event id to delete", min_value=0, step=1)
        if st.button("Confirm delete") and del_id:
            if db.delete_event(int(del_id)):
                st.success(f"Deleted event {del_id}")
                st.rerun()
            else:
                st.warning(f"No event with id {del_id}")
    else:
        st.info("No detection events recorded yet.")

with tab_experiments:
    st.subheader("Experiment run results (E1-E6)")
    exp_filter = st.text_input("Filter by experiment id (blank = all)")
    runs = db.list_experiment_runs(experiment_id=exp_filter or None, limit=200)
    if runs:
        for r in runs:
            with st.expander(f"[{r['id']}] {r['experiment_id']} — {r['created_at']}"):
                st.json(r["metrics_json"])
    else:
        st.info("No experiment runs recorded yet. Run scripts/run_full_eval.py.")
