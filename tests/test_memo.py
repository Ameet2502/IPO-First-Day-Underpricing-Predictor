"""The optional AI note writer must never pass through a changed number."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = """
import h, {faithful} from './api/memo.js';
const note='Price $22.00, first-day return of +50%, about $167M left. Risk under 5%. Not in this forecast: the order book, the VIX.';
const call=async(over={},reply='',ok=true)=>{globalThis.fetch=async()=>{if(reply==='throw')throw Error();return {ok,json:async()=>({choices:[{message:{content:reply}}]})}};
 let s,b;const res={setHeader(){},status(c){s=c;return res},json(x){b=x;return res},end(){return res}};
 await h({method:'POST',headers:{origin:'https://x.test'},body:{note},...over},res);return [s,b]};
process.env.ALLOWED_ORIGIN='https://x.test';const out={};
out.nokey=(await call())[0];process.env.GROQ_API_KEY='k';
out.good=(await call({},'At $22.00 we leave $167M behind; risk is under 5% and we expect +50%. The order book is not in this forecast.'))[0];
out.changed=(await call({},'At $22.00 we leave $176M behind. The order book is not in this.'))[0];
out.dropped=(await call({},'At $22.00 we leave $167M behind.'))[0];
out.down=(await call({},'x',false))[0];out.slow=(await call({},'throw'))[0];
out.stranger=(await call({headers:{origin:'https://evil.test'}}))[0];out.empty=(await call({body:{}}))[0];out.get=(await call({method:'GET'}))[0];
console.log(JSON.stringify(out));
"""


def test_memo_api():
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    p = subprocess.run(["node", "--input-type=module", "-e", JS], cwd=Path(__file__).resolve().parents[1],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == {"nokey": 503, "good": 200, "changed": 422, "dropped": 422, "down": 502, "slow": 504,
                                    "stranger": 403, "empty": 400, "get": 405}
