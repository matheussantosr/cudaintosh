"""The campaign's plan, resume logic and summary, without running any measurement (no GPU needed)."""

import json

from cudaintosh import campaign


def test_plan_names_are_unique_and_commands_write_to_out():
    for quick in (False, True):
        parts = campaign.plan(quick)
        names = [p.name for p in parts]
        assert len(names) == len(set(names))
        for p in parts:
            cmd = p.command(campaign.Path("x.json"))
            assert cmd[-2:] == ["--out", "x.json"]


def test_full_plan_covers_the_brief():
    names = {p.name for p in campaign.plan()}
    for model in ("smollm2-135m", "gpt2", "qwen2.5-0.5b"):
        assert any(n.startswith(f"speed-{model}") for n in names)
    assert {"search-smollm2-135m-float32", "search-smollm2-135m-float32-ckpt", "layers-float32",
            "bench-lockstep"} <= names


def test_dry_run_skips_parts_that_exist(tmp_path, capsys):
    parts = campaign.plan(quick=True)
    (tmp_path / f"{parts[0].name}.json").write_text("{}")
    log = campaign.run(parts, tmp_path, redo=False, dry_run=True, wait=0)
    assert [s for _, s in log] == ["skipped"] + ["planned"] * (len(parts) - 1)
    log = campaign.run(parts, tmp_path, redo=True, dry_run=True, wait=0)
    assert all(s == "planned" for _, s in log)


def test_summary_reads_results(tmp_path):
    def step(backend, seq, tps, ok=True, **kw):
        return {"backend": backend, "seq": seq, "ok": ok, "tokens_per_s": tps, "thermal": [0, 1], **kw}

    (tmp_path / "speed-x.json").write_text(json.dumps({
        "model": "org/Model-1", "dtype": "float32", "batch": 1,
        "results": [step("sdpa", 512, 1000.0), step("cudaintosh-adamw", 512, 1500.0, speedup=1.48),
                    step("sdpa", 4096, 0, ok=False), step("cudaintosh-adamw", 4096, 300.0)]}))
    (tmp_path / "search-x.json").write_text(json.dumps({
        "model": "org/Model-1", "dtype": "float32", "mode": "seq", "checkpointing": True,
        "results": [{"backend": "sdpa", "best": 3840}, {"backend": "cudaintosh-adamw", "best": 8192, "capped": True}]}))
    text = "\n".join(campaign.summary(tmp_path))
    assert "1.48x" in text and "out of memory" in text
    assert "3,840" in text and "8,192+" in text
    assert "THROTTLED" not in text
