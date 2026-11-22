from types import SimpleNamespace
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from typr.batched_eval import decoder_score,evaluate_batches

def test_decoder_score_ideal():
    m=dict(predicted_pause_histogram={"fractions":[.9,.1]},real_pause_histogram={"fractions":[.9,.1]},
        predicted_edit_rate=.16,real_edit_rate=.16,valid_stream_pct=100,completed_stream_pct=100,
        mean_normalized_char_edit_distance=0.)
    assert decoder_score(m)==0
    m["predicted_edit_rate"]=.01
    assert decoder_score(m)>1

def test_batch_eos_padding(tmp_path):
    class Tok:
        pad_token_id=0
        padding_side="right"
        def encode(self,text,**kwargs):return [3]*len(text)
        def convert_tokens_to_ids(self,text):return {"<START>":1,"<END>":2}[text]
        def decode(self,ids,**kwargs):return "".join({2:"<END>",3:"a"}[x] for x in ids)
    class Model:
        config=SimpleNamespace(use_cache=False)
        def parameters(self):yield torch.zeros(1)
        def eval(self):pass
        def generate(self,input_ids,attention_mask,**kwargs):
            assert attention_mask.tolist()==[[0,1,1],[1,1,1]]
            return torch.cat((input_ids,torch.tensor([[3,2,0],[3,3,2]])),dim=1)
    tok=Tok();model=Model()
    rows=[{"essay_id":"1","final_text":"a","events":"a"},
        {"essay_id":"2","final_text":"aa","events":"aa"}]
    result=evaluate_batches(model,tok,rows,tmp_path/"eval.json",batch_size=2)
    assert result["metrics"]["exact_final_match_pct"]==100
    assert result["metrics"]["completed_stream_pct"]==100
    assert tok.padding_side=="right" and model.config.use_cache is False
