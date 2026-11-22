import pytest
from types import SimpleNamespace
from typr.revision_train import revisions_only,RevisionBudget,run
from typr.revision import decode
from typr.events import replay

def test_revision_strip_preserves_text():
    stream='<W_1s><PASTE>cat<PASTE_END><SPAN>0:2<SPAN_END>ba'
    stripped=revisions_only(stream)
    assert '<W_' not in stripped and '<PASTE' not in stripped
    assert replay(decode(stripped)).text==replay(decode(stream)).text

def test_budget_callback(monkeypatch):
    import typr.revision_train as m
    now=[0.0];monkeypatch.setattr(m.time,'monotonic',lambda:now[0])
    b=RevisionBudget(10);control=SimpleNamespace(should_training_stop=False)
    b.on_train_begin(None,None,control)
    now[0]=9;b.on_step_end(None,None,control);assert not control.should_training_stop
    now[0]=10;b.on_step_end(None,None,control);assert control.should_training_stop

def test_gpu_unbounded_rejected(tmp_path):
    with pytest.raises(ValueError,match='finite walltime'):
        run(tmp_path,tmp_path/'out',model_name='not-loaded',allow_gpu=True)
