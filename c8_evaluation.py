
# c8_evaluation.py — Day 6 / Task C8: reduced evaluation suite
"""
Evaluation on 50 held-out HH-RLHF prompts:
- RM win-rate versus SFT for DPO, GRPO, RLVR, optionally PPO
- Monte Carlo sampled-token KL from pi_ref/SFT reference
- Sample response table for 5 prompts
- Resource table from saved metrics files where available

Runs models sequentially to reduce VRAM pressure.
"""
from data_pipeline import load_and_parse_hh_rlhf

import argparse, gc, json, os, time
from pathlib import Path
from typing import List, Dict
import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
import config


def dev(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")
def resolve(p):
    p=Path(p)
    if p.exists(): return str(p)
    q=Path.cwd()/str(p)
    return str(q) if q.exists() else str(p)
def write_json(path,obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path,"w",encoding="utf-8") as f: json.dump(obj,f,indent=2,ensure_ascii=False)

def load_policy(adapter_dir=None):
    local=os.path.isdir(str(config.POLICY_MODEL_NAME))
    tok=AutoTokenizer.from_pretrained(adapter_dir or config.POLICY_MODEL_NAME, local_files_only=os.path.isdir(str(adapter_dir)) if adapter_dir else local)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    tok.padding_side="left"
    base=AutoModelForCausalLM.from_pretrained(config.POLICY_MODEL_NAME, torch_dtype=getattr(config,"DTYPE",torch.bfloat16), local_files_only=local)
    base.config.pad_token_id=tok.pad_token_id; base.config.use_cache=True
    if adapter_dir:
        model=PeftModel.from_pretrained(base, resolve(adapter_dir), local_files_only=True)
    else: model=base
    model.to(dev()); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model,tok

@torch.no_grad()
def generate_responses(adapter_dir, prompts, max_new_tokens):
    model,tok=load_policy(adapter_dir)
    responses=[]; t0=time.time()
    for p in prompts:
        enc=tok(p,return_tensors="pt",truncation=True,max_length=getattr(config,"MAX_PROMPT_LEN",384)).to(dev())
        gen=model.generate(**enc,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
        responses.append(tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    elapsed=time.time()-t0
    del model; gc.collect();
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return responses, elapsed/max(1,len(prompts))

def load_rm(rm_adapter_dir):
    tok=AutoTokenizer.from_pretrained(resolve(rm_adapter_dir), local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    tok.padding_side="right"
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=getattr(config,"DTYPE",torch.bfloat16),bnb_4bit_use_double_quant=True)
    local=os.path.isdir(str(config.RM_BACKBONE_NAME))
    base=AutoModelForSequenceClassification.from_pretrained(config.RM_BACKBONE_NAME,num_labels=1,quantization_config=q,torch_dtype=getattr(config,"DTYPE",torch.bfloat16),device_map={"":0} if torch.cuda.is_available() else None,local_files_only=local)
    base.config.pad_token_id=tok.pad_token_id
    rm=PeftModel.from_pretrained(base, resolve(rm_adapter_dir), local_files_only=True); rm.eval()
    for p in rm.parameters(): p.requires_grad_(False)
    return rm,tok

def unwrap(m): return m.base_model.model if hasattr(m,"base_model") and hasattr(m.base_model,"model") else m
@torch.no_grad()
def score_rm(rm,tok,prompts,responses,max_len=512):
    texts=[p.rstrip()+" "+r.strip() for p,r in zip(prompts,responses)]
    scores=[]; base=unwrap(rm)
    for i in range(0,len(texts),4):
        enc=tok(texts[i:i+4],padding=True,truncation=True,max_length=max_len,return_tensors="pt")
        d=next(rm.parameters()).device; enc={k:v.to(d) for k,v in enc.items()}
        out=base.model(input_ids=enc["input_ids"],attention_mask=enc["attention_mask"],return_dict=True,use_cache=False)
        h=out.last_hidden_state; last=enc["attention_mask"].long().sum(1).sub(1).clamp(min=0); idx=torch.arange(h.size(0),device=h.device)
        scores.extend(base.score(h[idx,last]).squeeze(-1).float().cpu().tolist())
    return scores

def seq_logp(model,tok,prompt,response):
    text=prompt.rstrip()+" "+response.strip()
    pids=tok(prompt.rstrip(),add_special_tokens=False,truncation=True,max_length=getattr(config,"MAX_PROMPT_LEN",384))["input_ids"]
    enc=tok(text,return_tensors="pt",truncation=True,max_length=getattr(config,"MAX_SEQ_LEN",512)).to(dev())
    with torch.no_grad(): logits=model(**enc,use_cache=False).logits
    shift_logits=logits[:,:-1,:]; labels=enc["input_ids"][:,1:]
    logp=F.log_softmax(shift_logits,dim=-1).gather(-1,labels.unsqueeze(-1)).squeeze(-1)
    mask=torch.zeros_like(labels,dtype=torch.float); mask[:, max(0,len(pids)-1):]=1.0
    return float((logp*mask).sum().cpu()), float(mask.sum().clamp(min=1).cpu())

def mc_kl(adapter_dir, ref_adapter_dir, prompts, responses):
    model,tok=load_policy(adapter_dir); ref,rtok=load_policy(ref_adapter_dir)
    vals=[]
    for p,r in zip(prompts,responses):
        lp,n=seq_logp(model,tok,p,r); rlp,_=seq_logp(ref,rtok,p,r); vals.append((lp-rlp)/n)
    del model,ref; gc.collect();
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return float(np.mean(vals)), vals

def read_resource(paths):
    rows=[]
    for name,path in paths.items():
        p=Path(path)
        if p.exists():
            try:
                data=json.load(open(p,"r",encoding="utf-8")); rows.append({"name":name,"metrics_file":str(p),"summary_keys":list(data.keys())[:8]})
            except Exception as e: rows.append({"name":name,"metrics_file":str(p),"error":str(e)})
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n",type=int,default=50); ap.add_argument("--samples",type=int,default=5); ap.add_argument("--max_new_tokens",type=int,default=96)
    ap.add_argument("--sft",default="checkpoints/c2_sft_warmup/pi_theta_0"); ap.add_argument("--dpo",default="checkpoints/c4_dpo_aligned/pi_dpo_aligned")
    ap.add_argument("--grpo",default="checkpoints/c5_grpo_hh/pi_grpo_hh"); ap.add_argument("--rlvr",default="checkpoints/c6_rlvr_gsm8k/pi_rlvr_gsm8k")
    ap.add_argument("--ppo",default="checkpoints/c3_ppo_lightweight/pi_ppo_lightweight"); ap.add_argument("--rm",default="checkpoints/c1_reward_model")
    ap.add_argument("--output_dir",default="checkpoints/c8_evaluation")
    args=ap.parse_args(); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    triples=load_and_parse_hh_rlhf("test",max_examples=args.n); prompts=[t.prompt for t in triples]
    candidates={"sft":args.sft,"dpo":args.dpo,"grpo":args.grpo,"rlvr":args.rlvr,"ppo":args.ppo}
    candidates={k:v for k,v in candidates.items() if Path(resolve(v)).exists()}
    responses={}; time_per={}
    for name,path in candidates.items():
        print(f"Generating {name}..."); responses[name],time_per[name]=generate_responses(resolve(path),prompts,args.max_new_tokens)
    rm,rtok=load_rm(args.rm); rm_scores={}
    for name,rs in responses.items(): rm_scores[name]=score_rm(rm,rtok,prompts,rs,getattr(config,"MAX_SEQ_LEN",512))
    del rm; gc.collect();
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    winrates={}
    base=np.array(rm_scores["sft"])
    for name,sc in rm_scores.items():
        if name=="sft": continue
        arr=np.array(sc); winrates[name+"_vs_sft"]=float((arr>base).mean())
    kls={}
    for name,path in candidates.items():
        if name=="sft": continue
        print(f"KL {name} vs sft..."); kls[name],_=mc_kl(resolve(path),resolve(args.sft),prompts,responses[name])
    table=[]
    for i in range(min(args.samples,len(prompts))):
        row={"prompt_tail":prompts[i][-500:]}
        for name in candidates: row[name]=responses[name][i]
        table.append(row)
    resources=read_resource({"c1":"checkpoints/c1_reward_model/c1_metrics.json","c2":"checkpoints/c2_sft_warmup/c2_sft_metrics_and_samples.json","c4":"checkpoints/c4_dpo_aligned/c4_dpo_metrics.json","c5":"checkpoints/c5_grpo_hh/c5_grpo_metrics.json","c6":"checkpoints/c6_rlvr_gsm8k/c6_rlvr_metrics.json","c3":"checkpoints/c3_ppo_lightweight/c3_ppo_metrics.json"})
    result={"n":args.n,"models":candidates,"rm_winrates_vs_sft":winrates,"kl_vs_sft":kls,"time_per_generation_sec":time_per,"sample_response_table":table,"resource_table":resources,"rm_score_means":{k:float(np.mean(v)) for k,v in rm_scores.items()}}
    write_json(out/"c8_eval_results.json",result)
    write_json(out/"sample_response_table.json",table)
    print(json.dumps({k:result[k] for k in ["rm_winrates_vs_sft","kl_vs_sft","rm_score_means"]},indent=2))
    print(f"[OK] Saved C8 results to {out}")
if __name__=="__main__": main()
