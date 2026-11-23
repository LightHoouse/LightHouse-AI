from conftest import snap_of
from lab_ai.retrieval import state_match


def test_state_match_is_highest_for_the_step_the_student_is_at(steps, cases):
    snap = snap_of(cases, "c06")  # student at the DNS server assignment screen
    best = max(steps, key=lambda s: state_match(s, snap))
    assert best.stepId == "s_0006"


def test_recall_on_all_labeled_cases(retriever, cases):
    missed = []
    for c in cases:
        if c["expected"] is None:
            continue
        ids = {x.step.stepId for x in retriever.retrieve(snap_of(cases, c["id"]))}
        if c["expected"] not in ids:
            missed.append(c["id"])
    assert not missed, f"expected step missing from candidates for {missed}"


def test_start_of_chain_is_included_when_student_is_in_another_app(retriever, cases):
    ids = {x.step.stepId for x in retriever.retrieve(snap_of(cases, "c17"))}
    assert "s_0001" in ids


def test_candidates_are_capped_and_ordered_by_seq(retriever, cases):
    cands = retriever.retrieve(snap_of(cases, "c14"))
    assert len(cands) <= retriever.max_candidates
    seqs = [c.step.seq for c in cands]
    assert seqs == sorted(seqs)


def test_session_filter(steps, cases):
    from lab_ai.llm import FakeLLM
    from lab_ai.retrieval import Retriever

    other = steps[0].model_copy(deep=True)
    other.stepId, other.sessionId = "x_0001", "other-lab"
    r = Retriever([*steps, other], FakeLLM())
    ids = {c.step.stepId for c in r.retrieve(snap_of(cases, "c02"))}
    assert "x_0001" not in ids
