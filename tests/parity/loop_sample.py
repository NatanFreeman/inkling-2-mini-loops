"""Sample a rebuilt real request on the live server N times with logprobs (seeds 1000+), for loop_teacher.py.

    python3 loop_sample.py <task prefix> <request index> <n> <max tokens>   (in the folder holding reqs/)
"""
import json,glob,ssl,urllib.request,sys,time
ctx=ssl.create_default_context(cafile=__import__("os").path.expanduser(__import__("os").environ.get("INKLING_TLS_CA", "~/inkling/tls/tls.crt")))
key,i,n,maxt=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
f=glob.glob(f"reqs/*/{key}*.jsonl")[0]
body=[json.loads(l) for l in open(f) if json.loads(l)["i"]==i][0]["body"]
out=[]
for s in range(n):
    b=dict(body); b.pop("store",None); b.pop("stream_options",None); b["stream"]=False
    b["max_completion_tokens"]=maxt; b["return_token_ids"]=True; b["logprobs"]=True; b["top_logprobs"]=20; b["seed"]=1000+s
    b["kv_scope"]=f"loop-{key}-{i}-{s}"; b["cache_salt"]=f"loop-{key}-{i}"
    t=time.time()
    r=urllib.request.Request("https://127.0.0.1:8100/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})
    res=json.load(urllib.request.urlopen(r,context=ctx,timeout=3600))
    c=res["choices"][0]; txt=(c["message"].get("reasoning") or "")+(c["message"].get("content") or "")
    rep=max((txt.count(txt[j:j+30]) for j in range(0,min(len(txt),3000),50)),default=0)
    print(key,i,"seed",1000+s,"finish",c["finish_reason"],"tokens",len(c["token_ids"]),"max30charrepeat",rep,"%.0fs"%(time.time()-t),repr(txt[:120]),flush=True)
    out.append({"seed":1000+s,"prompt_ids":res["prompt_token_ids"],"token_ids":c["token_ids"],"logprobs":c["logprobs"]["content"],"text":txt,"finish":c["finish_reason"]})
json.dump(out,open(f"samples-{key}-{i}.json","w"))
