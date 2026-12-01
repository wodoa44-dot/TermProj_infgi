"""Inspect/enable Pages for this exact approved repository using existing Git auth.

Credentials pass only through process memory and HTTPS to api.github.com;
they are never printed, persisted or put in command arguments. No new token,
account, domain or repository is created. --enable is an explicit mutation.
"""
import argparse
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--enable",action="store_true");args=parser.parse_args()
    result=subprocess.run(["git","credential","fill"],input="protocol=https\nhost=github.com\n\n",capture_output=True,text=True,timeout=20,env={**os.environ,"GIT_TERMINAL_PROMPT":"0","GCM_INTERACTIVE":"Never"})
    credential=dict(line.split("=",1) for line in result.stdout.splitlines() if "=" in line)
    key=credential.get("password")
    if not key:raise SystemExit("No existing GitHub credential is available. Enable Pages in the repository settings.")
    endpoint="https://api.github.com/repos/wodoa44-dot/TermProj_infgi/pages"
    def request(method="GET",payload=None):
        req=urllib.request.Request(endpoint,data=json.dumps(payload).encode() if payload is not None else None,method=method,headers={"Authorization":"Bearer "+key,"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2026-03-10","User-Agent":"EF2039-Fieldwork","Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=30) as r:return json.load(r)
    try:state=request()
    except urllib.error.HTTPError as exc:
        if exc.code==404 and args.enable:
            try:state=request("POST",{"build_type":"legacy","source":{"branch":"main","path":"/"}})
            except urllib.error.HTTPError as error:raise SystemExit(f"GitHub rejected Pages setup: HTTP {error.code}. No credential printed.") from None
        else:raise SystemExit(f"Pages is unavailable: HTTP {exc.code}. Use --enable only when publication is authorized.") from None
    safe={k:state.get(k) for k in ["status","html_url","source","public","build_type","https_enforced"]}
    (Path(__file__).resolve().parents[1]/"docs/github_pages_status.json").write_text(json.dumps(safe,indent=2),encoding="utf-8")
    print(json.dumps(safe,indent=2))

if __name__=="__main__":main()
