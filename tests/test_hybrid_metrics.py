import pytest
from typr.hybrid_prepare import evaluate,edit_stats,tv

def test_metrics_exact_noops_and_size_distance():
    rows=[{"essay_id":"x","final_text":"cat","events":"car<DEL_1>t"}]
    m=evaluate(["cat<END>"],rows)
    assert m["strict_exact_pct"]==100
    assert m["predicted_edit_rate"]==0
    assert m["edit_size_tv"]==.5
    assert m["noop_delete_retype_pct"]==0
    m=evaluate(["cat<DEL_1>t<END>"],rows)
    assert m["noop_delete_retype_pct"]==100
    assert m["edit_size_tv"]==0
    assert edit_stats("ab<W_500><DEL_1><W_1s>bc")[1:]==(1,1)
    assert tv([1,2],[1,2])==0
    assert tv([1],[2])==1

def test_metric_references_are_required():
    with pytest.raises(ValueError):
        evaluate([],[])
