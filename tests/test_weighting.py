import json
import pytest
import torch
import torch.nn.functional as F
from typr.weighting import build_token_weights, weighted_causal_loss
from typr.tokenizer import load_tokenizer

def test_unit_weights_match_ce_and_gradient():
    torch.manual_seed(3)
    x = torch.randn(2,7,13,requires_grad=True)
    y = torch.tensor([[-100,-100,2,3,4,5,6],[-100,7,8,9,-100,-100,-100]])
    loss = weighted_causal_loss(x,y,torch.ones(13),chunk_size=3)
    expected = F.cross_entropy(x[:,:-1].reshape(-1,13),y[:,1:].reshape(-1),ignore_index=-100)
    assert torch.allclose(loss,expected)
    g = torch.autograd.grad(loss,x,retain_graph=True)[0]
    assert torch.allclose(g,torch.autograd.grad(expected,x)[0],atol=1e-7)

def test_weighted_normalization_and_mask():
    x = torch.zeros(1,4,3,requires_grad=True)
    y = torch.tensor([[-100,-100,1,2]])
    weights = torch.tensor([1.,4.,.2])
    got = weighted_causal_loss(x,y,weights,chunk_size=1)
    assert torch.allclose(got,torch.log(torch.tensor(3.)))
    got.backward()
    assert x.grad[0,0].abs().sum()==0
    assert x.grad[0,1].abs().sum()>x.grad[0,2].abs().sum()*10

def test_weights_train_only():
    class Tok:
        def __len__(self):return 9
        def get_vocab(self):
            return dict(zip(["text","<DEL_1>","<MOVE_-2>","<SEL_3>","<FDEL_2>",
                "<PASTE>","<PASTE_END>","<W_500>","<W_60s>"],range(9)))
    items = [{"labels":[-100]+[7]*100+[8]+[1]*10}]
    w,report = build_token_weights(Tok(),items,4,.5,.15)
    assert w[0]==1 and (w[1:7]==4).all() and w[7]==1
    assert abs(w[8].item()-.15)<1e-6
    assert report["<W_60s>"]["count"]==1
    with pytest.raises(ValueError):build_token_weights(Tok(),items,-1)

def test_qwen_loader_preserves_backend(tmp_path):
    from tokenizers import Tokenizer,models,pre_tokenizers
    from transformers import PreTrainedTokenizerFast,Qwen3Config
    raw = Tokenizer(models.WordLevel({"<UNK>":0,"cat":1},unk_token="<UNK>"))
    raw.pre_tokenizer=pre_tokenizers.Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token="<UNK>")
    tok.save_pretrained(tmp_path)
    Qwen3Config().save_pretrained(tmp_path)
    cfg=json.loads((tmp_path/"config.json").read_text())
    cfg["transformers_version"]="4.57.6"
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    loaded=load_tokenizer(tmp_path)
    assert loaded.backend_tokenizer.to_str()==tok.backend_tokenizer.to_str()
    assert loaded.encode("cat",add_special_tokens=False)==[1]
